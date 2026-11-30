"""Paper figures (Korean labels) from the saved result files. Writes figures/fig*.png (300 dpi) and .pdf.

fig1 pipeline schematic | fig2 per-subject RMSE by model | fig3 context & window length ablation
fig4 training-data protocols (paired per subject) | fig5 actual vs predicted angle (best / worst subject)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).parent
D = ROOT / "toro_loso_benchmark"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
BLUE, GRAY, INK, MUTED, GRID = "#2a78d6", "#8d8c87", "#0b0b0b", "#52514e", "#e3e2de"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "savefig.dpi": 300, "savefig.bbox": "tight"})


def sid(s):
    return int(str(s).split("/")[1])


def rows(file, key):
    r = json.loads((D / file).read_text(encoding="utf-8"))["per_subject"][key]
    return {sid(x["subject"]): x["rmse"] for x in r}


def abl(name):
    r = json.loads((D / f"abl_{name}.json").read_text(encoding="utf-8"))["per_subject"]
    return {sid(x["subject"]): x["rmse"] for x in r}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


def vec(d):
    return np.array([d[k] for k in sorted(d)])


# ------------------------------------------------------------------ fig1 pipeline
def fig1():
    fig, ax = plt.subplots(figsize=(9.0, 2.0))
    ax.set_xlim(-1, 99.5); ax.set_ylim(0, 24); ax.axis("off")
    steps = ["sEMG 2채널\n이두근·삼두근\n1024 Hz", "20–450 Hz\n필터", "600 ms 윈도우\n약 100 ms\n간격",
             "특징 129개\n+ 직전 2개 윈도우\n차이값", "MLP\n128-64", "각도 회귀\n0–90°"]
    n, w, gap = len(steps), 14.2, 2.6
    for i, s in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 5), w, 14, boxstyle="round,pad=0.2,rounding_size=1.2",
                                    fc="#f2f1ed" if i != 3 else "#dce8f8", ec=MUTED, lw=0.8))
        ax.text(x + w / 2, 12, s, ha="center", va="center", fontsize=7.6, linespacing=1.4)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.5, 12), (x + w + gap - 0.5, 12), arrowstyle="-|>",
                                         mutation_scale=7, color=MUTED, lw=0.9))
    ax.text(3 * (w + gap) + w / 2, 2.4, "시간 문맥 입력", ha="center", fontsize=7.6, color=BLUE)
    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------ fig2 per-subject RMSE by model
def fig2():
    models = [("릿지 회귀", rows("loso_ridge_mlp.json", "ridge")), ("STFT-CNN", rows("loso_wave_cnn_stft_cnn.json", "stft_cnn")),
              ("파형 CNN", rows("loso_wave_cnn_stft_cnn.json", "wave_cnn")), ("특징 + MLP", rows("loso_ridge_mlp.json", "mlp")),
              ("특징 + MLP\n+ 시간 문맥", rows("loso_mlp_ctx.json", "mlp_ctx"))]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    rng = np.random.default_rng(0)
    for i, (name, d) in enumerate(models):
        y = len(models) - 1 - i
        v = vec(d)
        c = BLUE if i == len(models) - 1 else GRAY
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=16, color=c, alpha=0.55, linewidths=0, zorder=3)
        ax.plot([v.mean()] * 2, [y - 0.32, y + 0.32], color=c if i == len(models) - 1 else INK, lw=2.2, zorder=4)
        ax.text(v.max() + 0.5, y, f"{v.mean():.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m[0] for m in models][::-1])
    ax.set_xlabel("피험자별 RMSE (°)")
    ax.set_xlim(4, 17.5)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.text(0.99, 0.02, "점: 피험자 1명, 굵은 선·숫자: 10명 평균", transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
    save(fig, "fig2_models")


# ------------------------------------------------------------------ fig3 ablations
def fig3():
    base = rows("loso_mlp_ctx.json", "mlp_ctx")
    ctx = {0: rows("loso_ridge_mlp.json", "mlp"), 1: abl("ctx1"), 2: base, 4: abl("ctx4")}
    win = {300: abl("win300"), 600: base, 1000: abl("win1000")}
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.5), sharey=True)
    for ax, data, xlabel, chosen, xt in ((axs[0], ctx, "직전 윈도우 수", 2, None), (axs[1], win, "윈도우 길이 (ms)", 600, None)):
        xs = list(data)
        m = np.array([vec(data[k]).mean() for k in xs])
        se = np.array([vec(data[k]).std(ddof=1) / np.sqrt(len(vec(data[k]))) for k in xs])
        pos = np.arange(len(xs))
        ax.errorbar(pos, m, yerr=se, color=BLUE, lw=1.6, marker="o", ms=5, capsize=3, mec="#fcfcfb", mew=0.8)
        for p_, x_, v_ in zip(pos, xs, m):
            ax.text(p_ + 0.1, v_ - 0.13, f"{v_:.2f}", ha="left", va="top", fontsize=7.5)
        ax.scatter([xs.index(chosen)], [m[xs.index(chosen)]], s=60, facecolors="none", edgecolors=INK, linewidths=1, zorder=5)
        ax.set_xticks(pos); ax.set_xticklabels(xs)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlim(-0.4, len(xs) - 0.6)
    axs[0].set_ylabel("RMSE (°), 평균 ± 표준오차")
    axs[0].set_ylim(6.7, 9.0)
    axs[0].set_title("(a) 시간 문맥 길이", fontsize=9, loc="left")
    axs[1].set_title("(b) 윈도우 길이 (문맥 2개)", fontsize=9, loc="left")
    save(fig, "fig3_ablation")


# ------------------------------------------------------------------ fig4 protocols (paired)
def fig4():
    ds = json.loads((D / "dataset_split.json").read_text(encoding="utf-8"))
    mx = json.loads((D / "mixed_training.json").read_text(encoding="utf-8"))["results"]
    ct = json.loads((D / "control.json").read_text(encoding="utf-8"))
    get = lambda d: {sid(k): v["all"]["rmse"] for k, v in d.items()}
    cols = [("같은 사람만\n학습", get(ds["within|mlp_ctx2"])), ("다른 사람만\n(새 피험자)", get(mx["cross (ref)"])),
            ("통제:\n다른 사람만,\n조기 종료 맞춤", get(ct)), ("다른 사람 +\n대상자 train\n(합친 학습)", get(mx["mixed_selected"]))]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    mat = np.array([vec(c[1]) for c in cols])
    for j in range(mat.shape[1]):
        ax.plot(range(len(cols)), mat[:, j], color=GRAY, lw=0.8, alpha=0.5, zorder=2)
    ax.scatter(np.repeat(range(len(cols)), mat.shape[1]), mat.ravel(), s=10, color=GRAY, alpha=0.6, zorder=3, linewidths=0)
    mean = mat.mean(1)
    ax.plot(range(len(cols)), mean, color=BLUE, lw=2.2, marker="o", ms=6, mec="#fcfcfb", zorder=5)
    for i, v in enumerate(mean):
        ax.text(i + 0.07, v + 0.3, f"{v:.2f}", color=BLUE, fontsize=8.5, fontweight="bold", zorder=6)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols], fontsize=7.6)
    ax.set_ylabel("RMSE (°)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.text(0.99, 0.98, "회색: 피험자별, 파랑: 10명 평균 (대상자 test 파일 기준)", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=MUTED)
    save(fig, "fig4_protocols")


# ------------------------------------------------------------------ fig5 time series example
def fig5():
    cache = OUT / "fig5_predictions.npz"
    per = rows("loso_mlp_ctx.json", "mlp_ctx")
    best, worst = min(per, key=per.get), max(per, key=per.get)
    if not cache.exists():
        import torch
        import train_toro_features_mlp as feat
        from eval_toro_loso_benchmark import context_features, fit_torch, mlp
        torch.set_num_threads(8)
        win = round(600 * feat.FS / 1000)
        d, s, emg, off, trial, end, _ = feat.load_windows(win)
        ang = d["window_angle_deg"].astype(np.float32)
        names = np.array([str(n) for n in d["trial"]])[trial]
        person = d["person"][trial]
        X = context_features(feat.build(emg, off, trial, end, np.arange(len(trial)), win,
                                        np.ones((len(off) - 1, 2), np.float32)), trial, end, 2)
        people = sorted(set(person))
        out = {}
        for tag, n in (("best", best), ("worst", worst)):
            p = f"toro/{n}"
            i = people.index(p)
            te, va = person == p, person == people[(i + 1) % len(people)]
            tr = ~te & ~va
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Z = torch.from_numpy(((X - mu) / sd).astype(np.float32))
            torch.manual_seed(0)
            pred = fit_torch(mlp(Z.shape[1]), Z[tr], ang[tr], Z[va], ang[va], Z[te], 0, 200, 25)
            rec = f"{p}_flex_test_0"
            m = names[te] == rec
            out[f"{tag}_t"] = (end[te][m] / 1024.0)
            out[f"{tag}_true"], out[f"{tag}_pred"] = ang[te][m], pred[m]
            out[f"{tag}_subject"] = n
        np.savez(cache, **out)
    z = np.load(cache)
    fig, axs = plt.subplots(2, 1, figsize=(6.0, 4.0), sharex=False)
    for ax, tag, lab in ((axs[0], "best", "오차가 가장 작은 피험자"), (axs[1], "worst", "오차가 가장 큰 피험자")):
        t = z[f"{tag}_t"]; t = t - t[0]
        tr_, pr = z[f"{tag}_true"], z[f"{tag}_pred"]
        rmse = float(np.sqrt(((tr_ - pr) ** 2).mean()))
        # break the lines where windows are missing (gap > 0.25 s) so no values are drawn across a gap
        brk = np.where(np.diff(t) > 0.25)[0] + 1
        t_b = np.insert(t, brk, np.nan)
        tr_b, pr_b = np.insert(tr_, brk, np.nan), np.insert(pr, brk, np.nan)
        ax.plot(t_b, tr_b, color=INK, lw=1.7, label="실제 각도 (IMU)")
        ax.plot(t_b, pr_b, color=BLUE, lw=1.2, label="예측 각도")
        ax.set_ylim(0, 100)
        ax.set_ylabel("각도 (°)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{lab}: S{int(z[f'{tag}_subject'])}, 부하 없음 test 기록, RMSE {rmse:.1f}°", fontsize=8.5, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False, ncol=2, fontsize=8.5)
    axs[1].set_xlabel("시간 (s)")
    fig.tight_layout()
    save(fig, "fig5_timeseries")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
