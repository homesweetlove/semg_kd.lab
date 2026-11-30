"""Few-shot per-subject calibration on top of the cross-subject model (leave-one-subject-out).

Protocol (no leakage):
  * pre-train on 8 subjects (early stop on 1 other subject) = the 'ctx2' baseline model;
  * for the held-out subject and each of its trials j: take c windows of trial j as the calibration set
    (mode 'first' = the first c windows = the first c*0.1 s of the trial; 'spread' = c windows evenly
    spaced over the trial), adapt, and evaluate on ALL windows of that subject's OTHER trials;
  * metrics are averaged over j, then over seeds; subjects are the unit of statistics.
Methods: zeroshot | affine (y = a*pred + b, a in [0.5, 1.5]) | finetune (all layers, lr picked on the
validation subject with the same protocol, never on the test subject).
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_toro_features_mlp as feat
from eval_toro_loso_benchmark import context_features, fit_torch, metrics, mlp
from make_loso_table import wilcoxon_exact

DIR = Path(__file__).parent / "toro_loso_benchmark"
LRS = (3e-4, 1e-3, 3e-3)
EPOCHS = 30


def predict(net, X):
    net.eval()
    with torch.inference_mode():
        return np.concatenate([np.clip(net(X[i:i + 512]).squeeze(1).numpy() * 90, 0, 90)
                               for i in range(0, len(X), 512)])


def finetune(net, X, y, lr, seed):
    net = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    yt = torch.from_numpy(y / 90)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            nn.functional.smooth_l1_loss(net(X[b]).squeeze(1), yt[b], beta=0.05).backward()
            opt.step()
    return net


def affine(p_cal, y_cal, p_test):
    if p_cal.std() < 5:
        return p_test
    a, _ = np.polyfit(p_cal, y_cal, 1)
    a = float(np.clip(a, 0.5, 1.5))
    b = y_cal.mean() - a * p_cal.mean()
    return np.clip(a * p_test + b, 0, 90)


def cal_indices(n, c, mode):
    return np.arange(c) if mode == "first" else np.linspace(0, n - 1, c).astype(int)


def evaluate_subject(net, X, y, trial, c, mode, methods, seed, lr=None):
    """Mean metrics over the subject's trials j (only trials with >= c windows). X/y/trial: this subject only."""
    out = {m: [] for m in methods}
    for j in np.unique(trial):
        idx_j = np.where(trial == j)[0]
        if len(idx_j) < c:
            continue
        cal = idx_j[cal_indices(len(idx_j), c, mode)]
        test = np.where(trial != j)[0]
        p_zero = predict(net, X[test])
        if "zeroshot" in methods:
            out["zeroshot"].append(metrics(p_zero, y[test]))
        if "affine" in methods:
            out["affine"].append(metrics(affine(predict(net, X[cal]), y[cal], p_zero), y[test]))
        if "finetune" in methods:
            out["finetune"].append(metrics(predict(finetune(net, X[cal], y[cal], lr, seed), X[test]), y[test]))
    return {m: ({k: float(np.mean([r[k] for r in v])) for k in v[0]} | {"n_trials": len(v)}) for m, v in out.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cs", default="25,50,100,200", help="calibration windows (0.1 s each)")
    ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--out", default="calibration")
    args = ap.parse_args()
    torch.set_num_threads(8)
    cs = [int(c) for c in args.cs.split(",")]
    win = round(600 * feat.FS / 1000)
    d, s, emg, off, trial, end, _ = feat.load_windows(win)
    ang = d["window_angle_deg"].astype(np.float32)
    person = d["person"][trial]
    X0 = feat.build(emg, off, trial, end, np.arange(len(trial)), win, np.ones((len(off) - 1, 2), np.float32))
    X = context_features(X0, trial, end, 2)
    people = sorted(set(person))
    per_trial_counts = np.bincount(trial)[np.unique(trial)]
    print(f"windows per trial: min {per_trial_counts.min()} median {int(np.median(per_trial_counts))}", flush=True)
    results = {}   # (mode, c, method) -> {subject: metrics}
    for i in [int(f) for f in args.folds.split(",")]:
        p = people[i]
        te, va = person == p, person == people[(i + 1) % len(people)]
        tr = ~te & ~va
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = torch.from_numpy(((X - mu) / sd).astype(np.float32))
        t0 = time.time()
        acc = {}
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            net = mlp(Z.shape[1])
            fit_torch(net, Z[tr], ang[tr], Z[va], ang[va], Z[te], seed, 200, 25)   # trains `net` in place
            for mode in ("first", "spread"):
                for c in cs:
                    # learning rate chosen on the validation subject (same protocol), never on the test subject
                    rm = {lr: evaluate_subject(net, Z[va], ang[va], trial[va], c, mode, ["finetune"], seed, lr)
                          for lr in LRS}
                    rm = {lr: v["finetune"]["rmse"] for lr, v in rm.items() if "finetune" in v}
                    lr = min(rm, key=rm.get) if rm else LRS[0]
                    r = evaluate_subject(net, Z[te], ang[te], trial[te], c, mode,
                                         ["zeroshot", "affine", "finetune"], seed, lr)
                    for m, v in r.items():
                        acc.setdefault((mode, c, m), []).append(v)
        for key, v in acc.items():
            results.setdefault(key, {})[p] = {k: float(np.mean([x[k] for x in v])) for k in v[0]}
        sample = results[("first", cs[1], "zeroshot")][p]["rmse"], results[("first", cs[1], "finetune")][p]["rmse"]
        print(f"fold {i + 1}/10 {p:>7} ({time.time() - t0:.0f}s) first-{cs[1]}: zeroshot RMSE {sample[0]:.2f} "
              f"-> finetune {sample[1]:.2f}", flush=True)

    DIR.mkdir(exist_ok=True)
    (DIR / f"{args.out}.json").write_text(json.dumps(
        {f"{m}|{mode}|{c}": subj for (mode, c, m), subj in results.items()}, indent=1), encoding="utf-8")
    table(results, cs, DIR / f"{args.out}_table.md")


def table(results, cs, path):
    lines = ["| mode | c (windows) | method | RMSE | MAE | within10 | within15 | ΔRMSE vs zeroshot | better | p |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for mode in ("first", "spread"):
        for c in cs:
            base = results.get((mode, c, "zeroshot"))
            if not base:
                continue
            for m in ("zeroshot", "affine", "finetune"):
                r = results.get((mode, c, m))
                if not r:
                    continue
                subj = sorted(set(r) & set(base))
                f = lambda k: np.mean([r[x][k] for x in subj])
                a, b = np.array([r[x]["rmse"] for x in subj]), np.array([base[x]["rmse"] for x in subj])
                extra = "-|-|-" if m == "zeroshot" else \
                    f"{np.mean(a - b):+.2f} | {int((a < b).sum())}/{len(subj)} | {wilcoxon_exact(a, b):.3f}"
                lines.append(f"| {mode} | {c} | {m} | {f('rmse'):.2f} | {f('mae'):.2f} | {f('within10'):.3f} | "
                             f"{f('within15'):.3f} | {extra} |")
    text = "\n".join(lines)
    print("\n" + text)
    path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
