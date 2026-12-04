"""Merge toro_loso_benchmark/*.json into one table + paired exact Wilcoxon tests vs. a reference model."""
import itertools
import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).parent / "toro_loso_benchmark"
KEYS = ["rmse", "mae", "r2", "r", "within10", "within15"]   # exact7 omitted: older runs used floor bins
ORDER = ["ridge", "wave_cnn", "stft_cnn", "mlp", "mlp_ctx", "mlp_smooth3", "mlp_smooth5", "mlp_smooth10"]


def wilcoxon_exact(a, b):
    """Two-sided exact signed-rank p-value for paired samples (n <= ~20)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1.0
    w = ranks[d > 0].sum()
    total = ranks.sum()
    stats = [sum(r for r, s in zip(ranks, signs) if s) for signs in itertools.product([0, 1], repeat=n)]
    stats = np.array(stats)
    return float(min(1.0, 2 * min((stats <= w).mean(), (stats >= w).mean())))


def main():
    per = {}
    for f in sorted(DIR.glob("loso_*.json")):
        for name, rows in json.loads(f.read_text(encoding="utf-8"))["per_subject"].items():
            per[name] = {r["subject"]: r for r in rows}
    names = [n for n in ORDER if n in per] + [n for n in per if n not in ORDER]
    subj = sorted(next(iter(per.values())))
    lines = ["| model | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for n in names:
        cells = []
        for k in KEYS:
            v = np.array([per[n][s][k] for s in subj])
            cells.append(f"{v.mean():.3f}±{v.std():.3f}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    ref = "mlp"
    lines += ["", f"Paired exact Wilcoxon vs `{ref}` over {len(subj)} subjects (RMSE; lower is better):",
              "| model | mean ΔRMSE | subjects better | p |", "|---|---|---|---|"]
    for n in names:
        if n == ref or ref not in per:
            continue
        a = np.array([per[n][s]["rmse"] for s in subj])
        b = np.array([per[ref][s]["rmse"] for s in subj])
        lines.append(f"| {n} | {np.mean(a - b):+.2f} | {int((a < b).sum())}/{len(subj)} | {wilcoxon_exact(a, b):.3f} |")
    text = "\n".join(lines)
    print(text)
    (DIR / "table.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
