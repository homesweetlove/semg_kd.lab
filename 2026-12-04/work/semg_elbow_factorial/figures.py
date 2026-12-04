"""Export paper-ready plots from the completed prediction and cost tables."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from protocol import FAMILIES, OUTPUT

STYLE = dict(zip(FAMILIES, zip(
    ("#222222", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C5B00"),
    ("o", "s", "^", "v", "D", "P"),
)))
LABELS = dict(zip(FAMILIES, ("MLP", "1D CNN", "LSTM", "GRU", "TCN", "Transformer")))
METRICS = (("mae", "MAE (°)", 1), ("rmse", "RMSE (°)", 1),
           ("within10", "절대오차 10° 이내 (%)", 100), ("within15", "절대오차 15° 이내 (%)", 100))


def curves(ax, data, metric, multiplier=1):
    for f in FAMILIES:
        rows = data.loc[data.family == f].sort_values("ms")
        if rows.empty:
            continue
        c, marker = STYLE[f]
        x, y = rows.ms, rows[metric] * multiplier
        ax.plot(x, y, label=LABELS[f], marker=marker, ms=4, color=c)
        if metric + "_ci_low" in rows:
            ax.fill_between(x, rows[metric + "_ci_low"] * multiplier,
                            rows[metric + "_ci_high"] * multiplier, color=c, alpha=.07)
    ax.set_xscale("log")
    ax.set_xticks([100, 200, 400, 600, 1000, 2000], [100, 200, 400, 600, 1000, 2000])
    ax.set_xlabel("전체 참조 신호 길이 (ms)")
    ax.grid(axis="y", linewidth=.4, alpha=.5)


def save(fig, path, name):
    fig.savefig(path / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(path / f"{name}.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    tables = OUTPUT / ("partial_tables" if args.partial else "tables")
    path = OUTPUT / ("partial_figures" if args.partial else "figures")
    path.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "axes.labelpad": 3, "axes.linewidth": .6})
    summary = pd.read_csv(tables / "summary.csv")
    people = pd.read_csv(tables / "by_subject.csv")
    cross = summary.query("stage == 'cross' and breakdown == 'overall' and subjects == 10 and seeds == 3")
    direct = summary.query("stage == 'direct' and breakdown == 'overall' and subjects == 10 and seeds == 3")
    if not cross.empty:
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
        for ax, (metric, label, multiplier) in zip(axes.ravel(), METRICS):
            curves(ax, cross, metric, multiplier)
            ax.set_ylabel(label)
        axes[0, 0].legend(ncol=2, frameon=False, fontsize=7)
        save(fig, path, "01_accuracy_by_history")

        middle = cross.query("ms == 800")
        if not middle.empty:
            fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
            labels = [LABELS[f] for f in middle.family]
            ax.barh(labels, middle.trainable_parameters, color="#4A6884")
            ax.set_xlabel("800 ms 조건의 학습 가능 파라미터 개수")
            save(fig, path, "02_model_parameters")
        if "processing_median_ms" in cross:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
            curves(axes[0], cross, "processing_median_ms")
            axes[0].set_ylabel("소프트웨어 처리 시간 중앙값 (ms)")
            curves(axes[1], cross, "processing_p95_ms")
            axes[1].set_ylabel("소프트웨어 처리 시간 95백분위 (ms)")
            axes[0].legend(ncol=2, frameon=False, fontsize=7)
            save(fig, path, "03_computation_by_history")

            fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.8), layout="constrained")
            for family, frame in cross.groupby("family"):
                c, marker = STYLE[family]
                for ax, variable in zip(axes, ("processing_median_ms", "trainable_parameters")):
                    ax.scatter(frame[variable], frame.rmse, label=LABELS[family],
                               marker=marker, color=c, s=25, alpha=.72)
            axes[0].set(xlabel="소프트웨어 처리 시간 중앙값 (ms)", ylabel="RMSE (°)")
            axes[1].set(xlabel="학습 가능 파라미터 개수", ylabel="RMSE (°)", xscale="log")
            axes[0].legend(frameon=False, ncol=2, fontsize=7)
            save(fig, path, "04_accuracy_vs_cost")

        values = people.query("stage == 'cross' and breakdown == 'overall' and ms == 800")
        eligible = middle.family.tolist()
        if eligible:
            fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
            xs = []
            for position, family in enumerate(eligible, 1):
                data = values.loc[values.family == family].groupby("person").rmse.mean()
                xs.append(data)
                ax.scatter(np.full(len(data), position) + np.linspace(-.12, .12, len(data)),
                           data, s=10, alpha=.7, color=STYLE[family][0])
            ax.boxplot(xs, showfliers=False, widths=.5, tick_labels=[LABELS[f] for f in eligible])
            ax.set_ylabel("800 ms 조건의 피험자별 RMSE (°)")
            save(fig, path, "05_subject_error")

        interaction = cross.pivot(index="family", columns="ms", values="rmse").reindex(FAMILIES).dropna(how="all")
        avg = interaction.to_numpy()
        residual = avg - np.nanmean(avg, axis=1, keepdims=True) - np.nanmean(avg, axis=0, keepdims=True) + np.nanmean(avg)
        fig, ax = plt.subplots(figsize=(8.2, 3.3), layout="constrained")
        limit = max(.01, np.nanmax(np.abs(residual)))
        im = ax.imshow(residual, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(interaction.shape[1]), list(interaction.columns))
        ax.set_yticks(range(interaction.shape[0]), [LABELS[f] for f in interaction.index])
        ax.set_xlabel("전체 참조 신호 길이 (ms)")
        fig.colorbar(im, ax=ax, label="RMSE 상호작용 잔차 (°)")
        save(fig, path, "06_architecture_history_interaction")
    if not direct.empty:
        native = direct.loc[direct.family.isin(["context_mlp", "ruelas"])].copy()
        if not native.empty:
            native["setting"] = native["split"] + " / " + native.preprocess
            figure, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
            settings = sorted(native.setting.unique())
            for j, (family, label, color) in enumerate((
                ("context_mlp", "시간 문맥 MLP", "#0072B2"), ("ruelas", "CNN–LSTM", "#D55E00")
            )):
                frame = native.loc[native.family == family].set_index("setting").reindex(settings)
                center = frame.rmse.to_numpy()
                yerr = np.maximum(0, np.vstack((center - frame.rmse_ci_low, frame.rmse_ci_high - center)))
                ax.errorbar(np.arange(len(settings)) + (j - .5) * .24, center, yerr=yerr,
                            color=color, fmt="o", capsize=3, label=label)
            ax.set_xticks(range(len(settings)), [
                ("LOSO" if "loso" in setting else "기록 분할") + "\n" +
                ("20–450 Hz" if "band20" in setting else "Ruelas 기반 필터")
                for setting in settings
            ])
            ax.set_ylabel("RMSE (°)")
            ax.legend(frameon=False, title="피험자 평균과 95% 신뢰구간")
            save(figure, path, "07_ruelas_matched_comparison")
    pareto = tables / "pareto.csv"
    if pareto.is_file():
        frame = pd.read_csv(pareto)
        fig, ax = plt.subplots(figsize=(6.8, 4.3), layout="constrained")
        ax.scatter(frame.processing_median_ms, frame.rmse, s=13, color="#ACBAC0", label="모든 조건")
        flags = frame.loc[frame.pareto_efficient]
        spot = ax.scatter(flags.processing_median_ms, flags.rmse, c=flags.ms, s=42,
                          cmap="viridis", edgecolors="#222222", linewidths=.3, label="네 지표의 파레토 전선")
        fig.colorbar(spot, ax=ax, label="전체 참조 신호 길이 (ms)")
        ax.set(xlabel="소프트웨어 처리 시간 중앙값 (ms)", ylabel="RMSE (°)")
        ax.legend(frameon=False)
        save(fig, path, "08_pareto")


if __name__ == "__main__":
    main()

