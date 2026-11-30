"""English-label figures sized for the journal layout (column width 3.25 in, full width 6.7 in). Writes figures_en/*.png"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).parent
D = ROOT / "toro_loso_benchmark"
OUT = ROOT / "figures_en"
OUT.mkdir(exist_ok=True)
BLUE, GRAY, INK, MUTED, GRID = "#1a5fb4", "#8d8c87", "#0b0b0b", "#52514e", "#e3e2de"
plt.rcParams.update({"font.family": "Arial", "font.size": 7.0, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "text.color": INK,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
COL, FULL = 3.25, 6.7


def sid(s):
    return int(str(s).split("/")[1])


def rows(file, key):
    r = json.loads((D / file).read_text(encoding="utf-8"))["per_subject"][key]
    return {sid(x["subject"]): x["rmse"] for x in r}


def abl(name):
    r = json.loads((D / f"abl_{name}.json").read_text(encoding="utf-8"))["per_subject"]
    return {sid(x["subject"]): x["rmse"] for x in r}


def vec(d):
    return np.array([d[k] for k in sorted(d)])


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("saved", name)


def fig1():
    fig, ax = plt.subplots(figsize=(FULL, 1.15))
    ax.set_xlim(-0.5, 99.5); ax.set_ylim(0, 22); ax.axis("off")
    steps = ["sEMG, 2 channels\nbiceps · triceps\n1024 Hz", "20–450 Hz\nband-pass filter", "600 ms window\n(~100 ms step)",
             "129 features + differences\nfrom the 2 preceding\nwindows", "MLP\n128-64", "Angle regression\n0–90°"]
    n, w, gap = len(steps), 14.4, 2.6
    for i, s in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 5), w, 13, boxstyle="round,pad=0.2,rounding_size=1.0",
                                    fc="#f2f1ed" if i != 3 else "#dce8f8", ec=MUTED, lw=0.6))
        ax.text(x + w / 2, 11.5, s, ha="center", va="center", fontsize=6.6, linespacing=1.35)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.4, 11.5), (x + w + gap - 0.4, 11.5), arrowstyle="-|>",
                                         mutation_scale=6, color=MUTED, lw=0.7))
    ax.text(3 * (w + gap) + w / 2, 2.2, "temporal-context input", ha="center", fontsize=6.6, color=BLUE)
    save(fig, "fig1_pipeline")


def fig2():
    models = [("Ridge regression", rows("loso_ridge_mlp.json", "ridge")), ("STFT-CNN", rows("loso_wave_cnn_stft_cnn.json", "stft_cnn")),
              ("Waveform CNN", rows("loso_wave_cnn_stft_cnn.json", "wave_cnn")), ("Feature MLP", rows("loso_ridge_mlp.json", "mlp")),
              ("Feature MLP\n+ temporal context", rows("loso_mlp_ctx.json", "mlp_ctx"))]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    rng = np.random.default_rng(0)
    for i, (name, d) in enumerate(models):
        y = len(models) - 1 - i
        v = vec(d)
        c = BLUE if i == len(models) - 1 else GRAY
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=8, color=c, alpha=0.6, linewidths=0, zorder=3)
        ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=c if i == len(models) - 1 else INK, lw=1.4, zorder=4)
        ax.text(v.max() + 0.35, y, f"{v.mean():.2f}", va="center", fontsize=6.9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m[0] for m in models][::-1], fontsize=6.9)
    ax.set_xlabel("RMSE per subject (°)")
    ax.set_xlim(4, 17.2)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    save(fig, "fig2_models")


def fig3():
    base = rows("loso_mlp_ctx.json", "mlp_ctx")
    ctx = {0: rows("loso_ridge_mlp.json", "mlp"), 1: abl("ctx1"), 2: base, 4: abl("ctx4")}
    win = {300: abl("win300"), 600: base, 1000: abl("win1000")}
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.9), sharey=True)
    for ax, data, xlabel, chosen in ((axs[0], ctx, "Number of preceding windows", 2), (axs[1], win, "Window length (ms)", 600)):
        xs = list(data)
        m = np.array([vec(data[k]).mean() for k in xs])
        se = np.array([vec(data[k]).std(ddof=1) / np.sqrt(len(vec(data[k]))) for k in xs])
        pos = np.arange(len(xs))
        ax.errorbar(pos, m, yerr=se, color=BLUE, lw=1.1, marker="o", ms=3.5, capsize=2.2, mec="#fcfcfb", mew=0.5, elinewidth=0.9)
        for p_, v_ in zip(pos, m):
            ax.text(p_ + 0.08, v_ - 0.1, f"{v_:.2f}", ha="left", va="top", fontsize=6.6)
        ax.scatter([xs.index(chosen)], [m[xs.index(chosen)]], s=34, facecolors="none", edgecolors=INK, linewidths=0.7, zorder=5)
        ax.set_xticks(pos); ax.set_xticklabels(xs)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_xlim(-0.4, len(xs) - 0.6)
    axs[0].set_ylabel("RMSE (°), mean ± SE")
    axs[0].set_ylim(6.7, 9.0)
    axs[0].set_title("(a) Temporal-context length", fontsize=7.1, loc="left")
    axs[1].set_title("(b) Window length (2 preceding windows)", fontsize=7.1, loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig3_ablation")


def fig4():
    ds = json.loads((D / "dataset_split.json").read_text(encoding="utf-8"))
    mx = json.loads((D / "mixed_training.json").read_text(encoding="utf-8"))["results"]
    ct = json.loads((D / "control.json").read_text(encoding="utf-8"))
    get = lambda d: {sid(k): v["all"]["rmse"] for k, v in d.items()}
    cols = [("Same person\nonly", get(ds["within|mlp_ctx2"])), ("Other people\nonly", get(mx["cross (ref)"])),
            ("Control:\nother people,\nearly stop on\ntarget", get(ct)), ("Mixed:\nother people +\ntarget train\nfiles", get(mx["mixed_selected"]))]
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    mat = np.array([vec(c[1]) for c in cols])
    for j in range(mat.shape[1]):
        ax.plot(range(len(cols)), mat[:, j], color=GRAY, lw=0.6, alpha=0.5, zorder=2)
    ax.scatter(np.repeat(range(len(cols)), mat.shape[1]), mat.ravel(), s=5, color=GRAY, alpha=0.6, zorder=3, linewidths=0)
    mean = mat.mean(1)
    ax.plot(range(len(cols)), mean, color=BLUE, lw=1.6, marker="o", ms=4, mec="#fcfcfb", mew=0.5, zorder=5)
    for i, v in enumerate(mean):
        ax.text(i + 0.07, v + 0.3, f"{v:.2f}", color=BLUE, fontsize=7.0, fontweight="bold", zorder=6)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols], fontsize=6.4)
    ax.set_ylabel("RMSE (°)")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.text(0.99, 0.98, "gray: each subject, blue: mean of 10", transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=MUTED)
    save(fig, "fig4_protocols")


def fig5():
    cache = ROOT / "figures" / "fig5_predictions.npz"
    if not cache.exists():          # the predictions are trained and cached by make_figures.py (*.npz is git-ignored)
        import subprocess
        import sys
        subprocess.run([sys.executable, str(ROOT / "make_figures.py")], check=True, cwd=ROOT)
    z = np.load(cache)
    fig, axs = plt.subplots(2, 1, figsize=(FULL, 3.0))
    for ax, tag, lab in ((axs[0], "best", "Smallest error"), (axs[1], "worst", "Largest error")):
        t = z[f"{tag}_t"]; t = t - t[0]
        tr_, pr = z[f"{tag}_true"], z[f"{tag}_pred"]
        rmse = float(np.sqrt(((tr_ - pr) ** 2).mean()))
        brk = np.where(np.diff(t) > 0.25)[0] + 1
        t_b = np.insert(t, brk, np.nan)
        ax.plot(t_b, np.insert(tr_, brk, np.nan), color=INK, lw=1.2, label="Actual angle (IMU)")
        ax.plot(t_b, np.insert(pr, brk, np.nan), color=BLUE, lw=0.8, label="Predicted angle")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Angle (°)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_title(f"{lab}: S{int(z[f'{tag}_subject'])}, no-load test record, RMSE {rmse:.1f}°", fontsize=7.0, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.99, 1.06), frameon=False, ncol=2, fontsize=6.9)
    axs[1].set_xlabel("Time (s)")
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig5_timeseries")


def conf_matrix():
    """Row-normalised confusion matrix (% of each true class), parsed from per_angle.md."""
    lines = (D / "per_angle.md").read_text(encoding="utf-8").splitlines()
    i = [k for k, l in enumerate(lines) if "혼동행렬" in l][0]
    rows = []
    for l in lines[i + 1:]:
        if re.match(r"^\| \d+° \|", l):
            cells = [c.strip() for c in l.strip().strip("|").split("|")]
            rows.append([int(x) for x in cells[1:]])
    assert len(rows) == 7 and all(len(r) == 7 for r in rows)
    return np.array(rows)


def fig6():
    m = conf_matrix()
    fig, ax = plt.subplots(figsize=(COL, 2.7))
    ax.imshow(m, cmap=LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE]), vmin=0, vmax=100, aspect="equal")
    ticks = [f"{15 * k}" for k in range(7)]
    ax.set_xticks(range(7)); ax.set_xticklabels(ticks)
    ax.set_yticks(range(7)); ax.set_yticklabels(ticks)
    ax.set_xlabel("Predicted class (°)")
    ax.set_ylabel("True class (°)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, 7, 1), minor=True); ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    ax.grid(which="minor", color="#d4d3ce", lw=0.5)
    ax.tick_params(which="minor", length=0)
    for i in range(7):
        for j in range(7):
            if m[i, j] >= 1:
                ax.text(j, i, f"{m[i, j]}", ha="center", va="center", fontsize=6.6, color="white" if m[i, j] > 50 else INK)
    save(fig, "fig6_confusion")



if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
