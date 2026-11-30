"""Mixed training: other subjects' data + the target subject's own *_train_* files, test on its *_test_* files.

Per held-out subject: training = every window of the 9 other subjects + the first 80 % (minus an 8-window gap) of the
target's train-file records, repeated k times (k = 1 or 10). The last 20 % of those train-file records is the early-stopping /
k-selection set. The target's *_test_* records are never used for training or selection.
Reference rows (within-subject, cross-subject) come from dataset_split.json (same test windows).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

import train_toro_features_mlp as feat
from eval_toro_calibration import predict
from eval_toro_dataset_split import GAP, SEEDS, mean_dicts, score, standardise
from eval_toro_loso_benchmark import context_features, fit_torch, mlp
from make_loso_table import wilcoxon_exact

DIR = Path(__file__).parent / "toro_loso_benchmark"
KS = (1, 10)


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
    X = context_features(X0, trial, end, 2)
    people = sorted(set(person))
    res = {}
    chosen = {}
    for i, p in enumerate(people):
        t0 = time.time()
        mine = person == p
        te = mine & (split == "test")
        tr_all = np.where(mine & (split == "train"))[0]
        own, va = [], []
        for t in np.unique(trial[tr_all]):
            idx = tr_all[trial[tr_all] == t]
            cut = int(0.8 * len(idx))
            own += list(idx[:max(cut - GAP, 1)]); va += list(idx[cut:])
        own, va = np.array(own), np.array(va)
        others = np.where(~mine)[0]
        vam = np.zeros(len(trial), bool); vam[va] = True
        trm = np.zeros(len(trial), bool); trm[others] = True; trm[own] = True
        Z = standardise(X, trm)
        per_k = {}
        for k in KS:
            idx_tr = np.concatenate([others] + [own] * k)
            preds, val_mae = [], []
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                net = mlp(Z.shape[1])
                preds.append(fit_torch(net, Z[idx_tr], ang[idx_tr], Z[vam], ang[vam], Z[te], seed, 200, 25))
                val_mae.append(float(np.abs(predict(net, Z[vam]) - ang[vam]).mean()))
            per_k[k] = (mean_dicts([score(q, ang, te, load) for q in preds]), float(np.mean(val_mae)))
            res.setdefault(f"mixed_k{k}", {})[p] = per_k[k][0]
        best = min(KS, key=lambda k: per_k[k][1])
        chosen[p] = best
        res.setdefault("mixed_selected", {})[p] = per_k[best][0]
        print(f"fold {i + 1}/10 {p:>7} ({time.time() - t0:.0f}s) RMSE k1 {per_k[1][0]['all']['rmse']:.2f} | "
              f"k10 {per_k[10][0]['all']['rmse']:.2f} | selected k={best}", flush=True)

    ref = json.loads((DIR / "dataset_split.json").read_text(encoding="utf-8"))
    res["within (ref)"] = ref["within|mlp_ctx2"]
    res["cross (ref)"] = ref["cross|mlp_ctx2"]
    (DIR / "mixed_training.json").write_text(json.dumps({"results": res, "selected_k": chosen}, indent=1), encoding="utf-8")
    order = ["within (ref)", "cross (ref)", "mixed_k1", "mixed_k10", "mixed_selected"]
    lines = ["| setting | RMSE | MAE | R2 | within10 | within15 | exact7 |", "|---|---|---|---|---|---|---|"]
    for n in order:
        cells = [f"{np.mean([res[n][p]['all'][k] for p in people]):.3f}±{np.std([res[n][p]['all'][k] for p in people]):.3f}"
                 for k in ("rmse", "mae", "r2", "within10", "within15", "exact7")]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "RMSE by load (mean over subjects):", "| setting | 0 g | 1360 g (3 lb) | 2270 g (5 lb) |", "|---|---|---|---|"]
    for n in order:
        lines.append(f"| {n} | " + " | ".join(f"{np.mean([res[n][p][L]['rmse'] for p in people]):.2f}"
                                              for L in ("0", "1360", "2270")) + " |")
    lines += ["", "Paired exact Wilcoxon on subject RMSE (10 subjects), mixed_selected vs ...:"]
    m = np.array([res["mixed_selected"][p]["all"]["rmse"] for p in people])
    for n in ("within (ref)", "cross (ref)", "mixed_k1", "mixed_k10"):
        o = np.array([res[n][p]["all"]["rmse"] for p in people])
        lines.append(f"- vs {n}: mean diff {np.mean(m - o):+.2f} deg, mixed better in {(m < o).sum()}/10, "
                     f"p={wilcoxon_exact(m, o):.3f}")
    lines.append(f"- selected k per subject: {chosen}")
    text = "\n".join(lines)
    print("\n" + text)
    (DIR / "mixed_training_table.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
