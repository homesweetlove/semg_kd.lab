"""Run or resume the predefined subject/record folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import platform
import random
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch import nn

from architectures import SequenceModel
from data import masks
from protocol import CACHE, HERE, OUTPUT, STAGES, schedule

EPOCHS = 20
PATIENCE = 5
MIN_EPOCHS = 9
BATCH = 512
LR = .004
WD = .001


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def evaluate(model, features):
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in features.split(BATCH)])


def normalized(x_train, x_val, x_test):
    mu = x_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd = x_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd = np.maximum(sd, 1e-6)
    return [torch.from_numpy((x - mu) / sd) for x in (x_train, x_val, x_test)], mu, sd


def fit(features, labels, family, seed):
    torch.manual_seed(seed)
    train, validation, test = features
    model = SequenceModel(family, train.shape[1:])
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    objective = nn.SmoothL1Loss(beta=.10)
    best = float("inf")
    best_epoch = 0
    state = {}
    losses = []
    started = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        batches = torch.randperm(len(train)).split(BATCH)
        train_sum = 0.
        for ids in batches:
            optim.zero_grad(set_to_none=True)
            loss = objective(model(train[ids]), labels[0][ids])
            loss.backward()
            optim.step()
            train_sum += loss.detach().item() * len(ids)
        model.eval()
        val_mae = float((evaluate(model, validation) - labels[1]).abs().mean())
        if not np.isfinite(val_mae):
            raise RuntimeError("Nonfinite validation loss")
        losses.append({"epoch": epoch, "train_smooth_l1": train_sum / len(train), "validation_mae_scaled": val_mae})
        if val_mae < best:
            best, best_epoch = val_mae, epoch
            state = {name: p.detach().clone() for name, p in model.state_dict().items()}
        if epoch >= MIN_EPOCHS and epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(state)
    return model, losses, best_epoch, perf_counter() - started


def run_group(payload):
    out, stage, spec, split, fold, seeds = payload
    folder = out / stage / spec.model_key / f"{split}_{fold:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    remaining = [seed for seed in seeds if not (folder / f"seed_{seed}.json").exists()]
    if not remaining:
        return 0
    path = CACHE / (spec.input_key + ".npy")
    index = np.load(CACHE / (spec.panel + "_index.npy"), allow_pickle=False)
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    audit = json.loads((OUTPUT / "data_audit.json").read_text(encoding="utf-8"))
    groups = {int(i): (rows["validation"], rows["test"]) for i, rows in audit["record_folds"].items()}
    train, validation, test = masks(index, split, fold, groups)
    scored = validation if split == "pilot" else test
    features, mean, std = normalized(x[train], x[validation], x[scored])
    scale = spec.group[1]
    y = [torch.from_numpy(index[m, 4].astype(np.float32) / scale) for m in (train, validation, scored)]
    for seed in remaining:
        model, losses, best_epoch, seconds = fit(features, y, spec.family, seed)
        pred = (evaluate(model, features[2]) * scale).numpy()
        if not np.isfinite(pred).all():
            raise RuntimeError("Nonfinite test predictions")
        checkpoint = folder / f"seed_{seed}.pt"
        torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        arrays = folder / f"seed_{seed}.npz"
        with arrays.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, target=index[scored, 4], prediction=pred, mean=mean, std=std,
                                record=index[scored, 0].astype(int), end=index[scored, 1].astype(int),
                                person=index[scored, 2].astype(int), load=index[scored, 3].astype(int))
        arrays.with_suffix(".tmp").replace(arrays)
        result = {
            **asdict(spec), "input_key": spec.input_key, "base_ms": spec.base_ms,
            "split": split, "fold": fold, "seed": seed, "epochs": losses,
            "best_epoch": best_epoch, "training_seconds": seconds,
            "train_n": int(train.sum()), "validation_n": int(validation.sum()),
            "prediction_n": len(pred), "scored": "validation" if split == "pilot" else "test",
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "prediction_file": str(arrays.relative_to(out)),
        }
        atomic_json(folder / f"seed_{seed}.json", result)
    return len(remaining)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def main():
    args = arguments()
    out = OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    requested = list(schedule(args.stage))
    config = {
        "stage": args.stage, "jobs": len(requested), "epochs": EPOCHS, "patience": PATIENCE,
        "min_epochs": MIN_EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WD,
        "seed_list": sorted({job[3] for job in requested}), "optimizer": "AdamW",
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "cpu_threads_per_fit": 1,
        "logical_processors": os.cpu_count(),
        "audit_sha256": hashlib.sha256((OUTPUT / "data_audit.json").read_bytes()).hexdigest(),
        "source_code": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in HERE.glob("*.py") if path.name in
                        {"data.py", "protocol.py", "architectures.py", "prepare.py", "train.py"}},
    }
    manifest = out / f"run_{args.stage}.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise RuntimeError(f"Resume configuration mismatch: {manifest}")
    atomic_json(manifest, config)
    groups = []
    for key, values in groupby(requested, key=lambda j: j[:3]):
        groups.append((out, args.stage, *key, tuple(job[3] for job in values)))
    random.Random(1203).shuffle(groups)
    initial = sum(1 for _ in (out / args.stage).glob("*/*/seed_*.json"))
    complete = initial
    began = perf_counter()
    print(f"{args.stage} {initial}/{len(requested)} resume; {args.workers} workers", flush=True)
    if args.workers == 1:
        init()
        for group in groups:
            complete += run_group(group)
            print(f"{complete}/{len(requested)} {group[2].model_key}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as executor:
            from concurrent.futures import as_completed
            futures = {executor.submit(run_group, item): item for item in groups}
            for index, future in enumerate(as_completed(futures), 1):
                count = future.result()
                complete += count
                if count and (args.stage == "pilot" or index % 5 == 0 or complete == len(requested)):
                    print(f"{complete}/{len(requested)} elapsed_s={perf_counter()-began:.1f}", flush=True)
    if complete != len(requested):
        raise RuntimeError(f"Expected {len(requested)} completed predictions, found {complete}")


if __name__ == "__main__":
    main()

