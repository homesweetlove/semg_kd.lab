"""Control for mixed training: cross-subject model (9 other subjects, NO target data in training) that is early-stopped
on exactly the same set as the mixed model (last 20 % of the target's *_train_* records). Only difference to
mixed_k1: the target's own first 80 % is (not) added to the training set."""
import json
import time
from pathlib import Path

import numpy as np
import torch

import train_toro_features_mlp as feat
from eval_toro_dataset_split import GAP, SEEDS, mean_dicts, score, standardise
from eval_toro_loso_benchmark import context_features, fit_torch, mlp
from make_loso_table import wilcoxon_exact

DIR = Path(__file__).parent / "toro_loso_benchmark"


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
    for i, p in enumerate(people):
        t0 = time.time()
        mine = person == p
        te = mine & (split == "test")
        tr_all = np.where(mine & (split == "train"))[0]
        va = []
        for t in np.unique(trial[tr_all]):
            idx = tr_all[trial[tr_all] == t]
            va += list(idx[int(0.8 * len(idx)):])
        vam = np.zeros(len(trial), bool); vam[np.array(va)] = True
        trm = ~mine
        Z = standardise(X, trm)
        preds = []
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            preds.append(fit_torch(mlp(Z.shape[1]), Z[trm], ang[trm], Z[vam], ang[vam], Z[te], seed, 200, 25))
        res[p] = mean_dicts([score(q, ang, te, load) for q in preds])
        print(f"fold {i + 1}/10 {p:>7} ({time.time() - t0:.0f}s) control RMSE {res[p]['all']['rmse']:.2f}", flush=True)

    mixed = json.loads((DIR / "mixed_training.json").read_text(encoding="utf-8"))["results"]
    rows = {"cross (ref, early-stop on other subject)": mixed["cross (ref)"],
            "control: cross, early-stop on target tail": res,
            "mixed_k1 (+ target train files)": mixed["mixed_k1"],
            "mixed_selected": mixed["mixed_selected"]}
    (DIR / "control.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = ["| setting | RMSE | MAE | R2 | within10 | within15 |", "|---|---|---|---|---|---|"]
    for n, v in rows.items():
        cells = [f"{np.mean([v[p]['all'][k] for p in people]):.3f}±{np.std([v[p]['all'][k] for p in people]):.3f}"
                 for k in ("rmse", "mae", "r2", "within10", "within15")]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "Paired exact Wilcoxon on subject RMSE (10 subjects):"]
    c = np.array([res[p]["all"]["rmse"] for p in people])
    for name, key in (("cross (ref)", "cross (ref)"), ("mixed_k1", "mixed_k1"), ("mixed_selected", "mixed_selected")):
        o = np.array([mixed[key][p]["all"]["rmse"] for p in people])
        lines.append(f"- control vs {name}: mean diff {np.mean(c - o):+.2f} deg, control better in {(c < o).sum()}/10, "
                     f"p={wilcoxon_exact(c, o):.3f}")
    text = "\n".join(lines)
    print("\n" + text)
    (DIR / "control_table.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
