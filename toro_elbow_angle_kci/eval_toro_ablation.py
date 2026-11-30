"""Ablations for the feature-MLP (+ temporal context) on the leave-one-subject-out protocol.

Baseline = 600 ms window, all features, ctx=2 (toro_loso_benchmark/loso_mlp_ctx.json 'mlp_ctx').
Each configuration changes exactly one factor. Same folds, seeds and early stopping as the benchmark.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import train_toro_features_mlp as feat
from eval_toro_loso_benchmark import context_features, fit_torch, metrics, mlp
from make_loso_table import wilcoxon_exact

DIR = Path(__file__).parent / "toro_loso_benchmark"
SEG = 32  # columns per segment: logRMS,logMAV,WL (0-5) | ZC,SSC (6-9) | spectral (10-31)


def drop_columns(group):
    cols = []
    for s in range(4):                      # segment 0 = whole window, 1-3 = thirds
        o = SEG * s
        if group == "no_amp":
            cols += range(o, o + 6)
        elif group == "no_zcssc":
            cols += range(o + 6, o + 10)
        elif group == "no_spec":
            cols += range(o + 10, o + 32)
        elif group == "no_thirds" and s > 0:
            cols += range(o, o + SEG)
    return cols


CONFIGS = {
    "ctx1": dict(ctx=1), "ctx4": dict(ctx=4),
    "win300": dict(window=300), "win1000": dict(window=1000),
    "no_amp": dict(drop="no_amp"), "no_zcssc": dict(drop="no_zcssc"),
    "no_spec": dict(drop="no_spec"), "no_thirds": dict(drop="no_thirds"),
}


def run_config(name, cfg, seeds):
    window, ctx, drop = cfg.get("window", 600), cfg.get("ctx", 2), cfg.get("drop")
    win = round(window * feat.FS / 1000)
    d, s, emg, off, trial, end, _ = feat.load_windows(win)
    ang = d["window_angle_deg"].astype(np.float32)
    person = d["person"][trial]
    X = feat.build(emg, off, trial, end, np.arange(len(trial)), win, np.ones((len(off) - 1, 2), np.float32))
    if drop:
        X = np.delete(X, drop_columns(drop), axis=1)
    X = context_features(X, trial, end, ctx)
    people = sorted(set(person))
    rows = []
    for i, p in enumerate(people):
        te, va = person == p, person == people[(i + 1) % len(people)]
        tr = ~te & ~va
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        z = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
        per = []
        for sd_ in range(seeds):
            torch.manual_seed(sd_)
            q = fit_torch(mlp(X.shape[1]), z(X[tr]), ang[tr], z(X[va]), ang[va], z(X[te]), sd_, 200, 25)
            per.append(metrics(q, ang[te]))
        rows.append({k: float(np.mean([m[k] for m in per])) for k in per[0]} | {"subject": p})
    return rows, X.shape[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(8)
    for name in args.configs.split(","):
        t0 = time.time()
        rows, n_feat = run_config(name, CONFIGS[name], args.seeds)
        (DIR / f"abl_{name}.json").write_text(json.dumps({"name": name, "cfg": CONFIGS[name], "n_features": n_feat,
                                                          "per_subject": rows}, indent=1), encoding="utf-8")
        print(f"{name:<10} features {n_feat:>4} | RMSE {np.mean([r['rmse'] for r in rows]):.3f} | "
              f"within10 {np.mean([r['within10'] for r in rows]):.3f} | {time.time() - t0:.0f}s", flush=True)
    table()


def table():
    ref_files = {"ctx0 (mlp)": ("loso_ridge_mlp.json", "mlp"), "ctx2 (baseline)": ("loso_mlp_ctx.json", "mlp_ctx")}
    runs = {}
    for label, (f, key) in ref_files.items():
        runs[label] = {r["subject"]: r for r in json.loads((DIR / f).read_text(encoding="utf-8"))["per_subject"][key]}
    for f in sorted(DIR.glob("abl_*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        runs[j["name"]] = {r["subject"]: r for r in j["per_subject"]}
    base = runs["ctx2 (baseline)"]
    subj = sorted(base)
    keys = ["rmse", "mae", "r2", "within10", "within15"]
    lines = ["| config | " + " | ".join(keys) + " | ΔRMSE vs baseline | subjects better | p |", "|---|" + "---|" * (len(keys) + 3)]
    for n, r in runs.items():
        cells = [f"{np.mean([r[s][k] for s in subj]):.3f}" for k in keys]
        a = np.array([r[s]["rmse"] for s in subj]); b = np.array([base[s]["rmse"] for s in subj])
        extra = "–|–|–" if r is base else f"{np.mean(a - b):+.2f} | {int((a < b).sum())}/10 | {wilcoxon_exact(a, b):.3f}"
        lines.append(f"| {n} | " + " | ".join(cells) + " | " + extra + " |")
    text = "\n".join(lines)
    print("\n" + text)
    (DIR / "ablation_table.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
