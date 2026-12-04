"""Dataset-provided split (train files -> test files) vs. cross-subject (LOSO), same test windows.

Within-subject: for each subject, train on that subject's *_train_* records (3 loads), test on its *_test_*
records. Early stopping uses the last 20 % of every training record (an 8-window gap is dropped before it).
Cross-subject: the LOSO model of the benchmark (8 train subjects, 1 early-stopping subject), but evaluated
ONLY on the held-out subject's *_test_* records, so both protocols are scored on identical windows.
Also reports the three loads (0 g, 1360 g ~ 3 lb, 2270 g ~ 5 lb) separately.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

import train_toro_features_mlp as feat
from eval_toro_loso_benchmark import context_features, fit_torch, metrics, mlp, ridge_fit_predict
from make_loso_table import wilcoxon_exact

DIR = Path(__file__).parent / "toro_loso_benchmark"
SEEDS = 3
GAP = 8


def standardise(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return torch.from_numpy(((X - mu) / sd).astype(np.float32))


def score(pred, ang, te, load):
    out = {"all": metrics(pred, ang[te])}
    for L in (0, 1360, 2270):
        m = load[te] == L
        out[str(L)] = metrics(pred[m], ang[te][m])
    return out


def mean_dicts(ds):
    return {g: {k: float(np.mean([d[g][k] for d in ds])) for k in ds[0][g]} for g in ds[0]}


def main():
    torch.set_num_threads(8)
    win = round(600 * feat.FS / 1000)
    d, s, emg, off, trial, end, _ = feat.load_windows(win)
    ang = d["window_angle_deg"].astype(np.float32)
    names = [str(n) for n in d["trial"]]
    split = np.array(["test" if "_test_" in n else "train" for n in names])[trial]
    load = np.array([int(n.rsplit("_", 1)[1]) for n in names])[trial]
    person = d["person"][trial]
    X0 = feat.build(emg, off, trial, end, np.arange(len(trial)), win, np.ones((len(off) - 1, 2), np.float32))
    FS_ = {"ctx0": X0, "ctx2": context_features(X0, trial, end, 2)}
    people = sorted(set(person))
    res = {}   # (protocol, model) -> {subject: scores}

    for i, p in enumerate(people):
        t0 = time.time()
        # ---------- within-subject: train files -> test files
        mine = person == p
        te = mine & (split == "test")
        tr_all = np.where(mine & (split == "train"))[0]
        tr, va = [], []
        for t in np.unique(trial[tr_all]):
            idx = tr_all[trial[tr_all] == t]
            cut = int(0.8 * len(idx))
            tr += list(idx[:max(cut - GAP, 1)]); va += list(idx[cut:])
        tr, va = np.array(tr), np.array(va)
        trm, vam = np.zeros(len(trial), bool), np.zeros(len(trial), bool)
        trm[tr], vam[va] = True, True
        for fs_name, X in FS_.items():
            Z = standardise(X, trm)
            preds = []
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                preds.append(fit_torch(mlp(Z.shape[1]), Z[trm], ang[trm], Z[vam], ang[vam], Z[te], seed, 200, 25))
            res.setdefault(("within", f"mlp_{fs_name}"), {})[p] = mean_dicts([score(q, ang, te, load) for q in preds])
        Zr = X0
        mu, sd = Zr[trm].mean(0), Zr[trm].std(0) + 1e-6
        z = lambda a: (a - mu) / sd
        res.setdefault(("within", "ridge_ctx0"), {})[p] = score(
            ridge_fit_predict(z(Zr[trm]), ang[trm], z(Zr[vam]), ang[vam], z(Zr[te])), ang, te, load)

        # ---------- cross-subject (LOSO), scored on this subject's test-file windows only
        vap = person == people[(i + 1) % len(people)]
        trl = ~mine & ~vap
        for fs_name, X in FS_.items():
            Z = standardise(X, trl)
            preds = []
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                preds.append(fit_torch(mlp(Z.shape[1]), Z[trl], ang[trl], Z[vap], ang[vap], Z[te], seed, 200, 25))
            res.setdefault(("cross", f"mlp_{fs_name}"), {})[p] = mean_dicts([score(q, ang, te, load) for q in preds])
        w, c = res[("within", "mlp_ctx2")][p]["all"]["rmse"], res[("cross", "mlp_ctx2")][p]["all"]["rmse"]
        print(f"fold {i + 1}/10 {p:>7} ({time.time() - t0:.0f}s) ctx2 RMSE within {w:.2f} | cross {c:.2f}", flush=True)

    DIR.mkdir(exist_ok=True)
    (DIR / "dataset_split.json").write_text(json.dumps({f"{a}|{b}": v for (a, b), v in res.items()}, indent=1),
                                           encoding="utf-8")
    lines = ["| protocol | model | RMSE | MAE | R2 | within10 | within15 | exact7 |", "|---|---|---|---|---|---|---|---|"]
    for (a, b), v in res.items():
        cells = [f"{np.mean([v[p]['all'][k] for p in people]):.3f}±{np.std([v[p]['all'][k] for p in people]):.3f}"
                 for k in ("rmse", "mae", "r2", "within10", "within15", "exact7")]
        lines.append(f"| {a} | {b} | " + " | ".join(cells) + " |")
    lines += ["", "RMSE by load (mean over subjects):", "| protocol | model | 0 g | 1360 g (3 lb) | 2270 g (5 lb) |", "|---|---|---|---|---|"]
    for (a, b), v in res.items():
        lines.append(f"| {a} | {b} | " + " | ".join(f"{np.mean([v[p][L]['rmse'] for p in people]):.2f}"
                                                    for L in ("0", "1360", "2270")) + " |")
    w = np.array([res[("within", "mlp_ctx2")][p]["all"]["rmse"] for p in people])
    c = np.array([res[("cross", "mlp_ctx2")][p]["all"]["rmse"] for p in people])
    w0 = np.array([res[("within", "mlp_ctx0")][p]["all"]["rmse"] for p in people])
    c0 = np.array([res[("cross", "mlp_ctx0")][p]["all"]["rmse"] for p in people])
    lines += ["", "Paired exact Wilcoxon on subject RMSE (10 subjects):",
              f"- within vs cross, ctx2: mean diff {np.mean(w - c):+.2f} deg, within better in {(w < c).sum()}/10, p={wilcoxon_exact(w, c):.3f}",
              f"- ctx2 vs ctx0 within-subject: mean diff {np.mean(w - w0):+.2f} deg, ctx2 better in {(w < w0).sum()}/10, p={wilcoxon_exact(w, w0):.3f}",
              f"- ctx2 vs ctx0 cross-subject: mean diff {np.mean(c - c0):+.2f} deg, ctx2 better in {(c < c0).sum()}/10, p={wilcoxon_exact(c, c0):.3f}"]
    text = "\n".join(lines)
    print("\n" + text)
    (DIR / "dataset_split_table.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
