"""Strict |angle error| <= 15 deg, on the fixed split and leave-one-subject-out (new subjects).

Reuses features / regress-then-bin MLP from train_toro_features_mlp.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_toro_features_mlp as m

FS = m.FS


def fit_predict(xtr, atr, xva, ava, xte, args, seed):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    t = lambda a: torch.from_numpy((a - mu) / sd)
    Xtr, Xva, Xte = t(xtr), t(xva), t(xte)
    Atr = torch.from_numpy(atr / 90)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pred = lambda X: np.clip(net(X).squeeze(1).numpy() * 90, 0, 90)
    best, stale, state = 1e9, 0, None
    for _ in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Atr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            nn.functional.smooth_l1_loss(net(Xtr[b]).squeeze(1), Atr[b], beta=0.05).backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            mae = np.abs(pred(Xva) - ava).mean()
        if mae < best:
            best, stale, state = mae, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.inference_mode():
        return pred(Xte)


def summarize(p, a):
    err = np.abs(p - a)
    lab, pb = np.clip(np.rint(a / 15).astype(int), 0, 6), np.clip(np.rint(p / 15).astype(int), 0, 6)
    return {"within15deg": float((err <= 15).mean()), "within10deg": float((err <= 10).mean()),
            "mae_deg": float(err.mean()), "exact_bin": float((lab == pb).mean()),
            "adjacent_bin": float((abs(lab - pb) <= 1).mean()), "n": int(len(a))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window-ms", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("toro_within15_report"))
    args = ap.parse_args()
    torch.set_num_threads(8)
    win = round(args.window_ms * FS / 1000)
    d, s, emg, off, trial, end, _ = m.load_windows(win)
    scale = m.record_scale(emg, off, "record")
    ang = d["window_angle_deg"].astype(np.float32)
    person = d["person"][trial]
    allidx = np.arange(len(trial))
    X = m.build(emg, off, trial, end, allidx, win, scale)
    report = {"window_ms": args.window_ms}

    # 1) fixed split (same records may share subjects across splits)
    res = [summarize(fit_predict(X[s["train"]], ang[s["train"]], X[s["validation"]], ang[s["validation"]],
                                 X[s["test"]], args, sd), ang[s["test"]]) for sd in range(args.seeds)]
    report["fixed_split_test"] = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    print("fixed split test:", {k: round(v, 3) for k, v in report["fixed_split_test"].items()}, flush=True)

    # 2) leave-one-subject-out: unseen subject; validation = next subject (early stopping only)
    people = sorted(set(person))
    rows = []
    for i, p in enumerate(people):
        te = person == p
        va = person == people[(i + 1) % len(people)]
        tr = ~te & ~va
        preds = np.mean([fit_predict(X[tr], ang[tr], X[va], ang[va], X[te], args, sd)
                         for sd in range(args.seeds)], axis=0)
        r = summarize(preds, ang[te]) | {"subject": p}
        rows.append(r)
        print(f"LOSO {p:>7}: within15 {r['within15deg']:.3f} | MAE {r['mae_deg']:.1f} | exact {r['exact_bin']:.3f}",
              flush=True)
    w = np.array([r["n"] for r in rows], float)
    report["loso"] = {"per_subject": rows,
                      "pooled": {k: float(np.average([r[k] for r in rows], weights=w))
                                 for k in ("within15deg", "within10deg", "mae_deg", "exact_bin", "adjacent_bin")},
                      "min_subject_within15": float(min(r["within15deg"] for r in rows))}
    print("LOSO pooled:", {k: round(v, 3) for k, v in report["loso"]["pooled"].items()},
          "| worst subject within15:", round(report["loso"]["min_subject_within15"], 3))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
