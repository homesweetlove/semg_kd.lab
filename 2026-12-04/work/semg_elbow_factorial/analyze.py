"""Recompute scores from predictions, then aggregate at participant level."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from protocol import LENGTHS, OUTPUT, SEEDS, schedule

METRICS = ("mae", "rmse", "r2", "pearson", "within5", "within10", "within15", "within20")
GROUPS = ("stage", "model_key", "split")
KEYS = ("family", "panel", "ms", "base_ms", "preprocess", "kind", "context_hop", "lags")
TARGETS = (0.70, 0.75, 0.80, 0.85, 0.90)


def score(target, prediction):
    error = prediction - target
    absolute = np.abs(error)
    centered = target - target.mean()
    estimated = prediction - prediction.mean()
    var = centered @ centered
    den = np.sqrt(var * (estimated @ estimated))
    return dict(
        mae=float(absolute.mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
        r2=1 - (error @ error) / var if var else np.nan,
        pearson=float((centered @ estimated) / den) if den else np.nan,
        bias=float(error.mean()),
        **{f"within{angle}": float((absolute <= angle).mean()) for angle in (5, 10, 15, 20)},
    )


def rows_for(stage):
    for path in (OUTPUT / stage).glob("*/*/seed_*.json"):
        info = json.loads(path.read_text(encoding="utf-8"))
        info.update(stage=stage, model_key=path.parents[1].name)
        pred_file = OUTPUT / info["prediction_file"]
        checkpoint = path.with_suffix(".pt")
        assert checkpoint.stat().st_size == info["checkpoint_bytes"]
        with np.load(pred_file, allow_pickle=False) as raw:
            arrays = {key: raw[key] for key in ("record", "person", "end", "load", "target", "prediction")}
        assert len(arrays["prediction"]) == info["prediction_n"]
        yield info, arrays


def person_scores(stage):
    """Membership policy is validated on unique record+timestamp rows, never window averages."""
    cells, fits, lags = [], [], []
    pending = {}
    for info, arrays in rows_for(stage):
        row = {k: info[k] for k in (*GROUPS, *KEYS, "seed", "fold", "parameters", "trainable_parameters",
                                   "checkpoint_bytes", "best_epoch", "training_seconds", "prediction_n")}
        fits.append({**row, **score(arrays["target"], arrays["prediction"])})
        key = tuple(row[k] for k in (*GROUPS, "seed"))
        pending.setdefault(key, []).append((row, arrays))

    reference = {}
    for group in pending.values():
        info = {k: group[0][0][k] for k in (*GROUPS, *KEYS, "seed", "parameters", "trainable_parameters")}
        arrays = {k: np.concatenate([a[k] for _, a in group]) for k in group[0][1]}
        order = np.lexsort((arrays["end"], arrays["record"]))
        arrays = {k: a[order] for k, a in arrays.items()}
        points = np.column_stack((arrays["record"], arrays["end"], arrays["target"]))
        assert len(points) == len(np.unique(points[:, :2], axis=0))
        if len(group) == 10:
            anchor = reference.setdefault(info["panel"], points)
            np.testing.assert_array_equal(points, anchor)
        angle_group = (arrays["target"] // 15).astype(int) * 15
        for subject in np.unique(arrays["person"]):
            subject_mask = arrays["person"] == subject
            analyses = [("overall", 0, subject_mask)]
            analyses.extend(("angle_deg_start", int(a), subject_mask & (angle_group == a))
                            for a in np.unique(angle_group[subject_mask]))
            analyses.extend(("load_g", int(a), subject_mask & (arrays["load"] == a))
                            for a in np.unique(arrays["load"][subject_mask]))
            if stage == "direct":
                groups_by_angle = np.where(arrays["target"] <= 90, 0, 1)
                analyses.extend(("angle_range", int(a), subject_mask & (groups_by_angle == a))
                                for a in np.unique(groups_by_angle[subject_mask]))
            for kind, value, mask in analyses:
                cells.append({**info, "person": subject, "breakdown": kind, "level": value,
                              "count": int(mask.sum()), **score(arrays["target"][mask], arrays["prediction"][mask])})
        if info["seed"] == SEEDS[0] and stage != "pilot" and len(group) == 10:
            lags.extend(lag_analysis(info, arrays))
    return cells, fits, lags


def lag_analysis(info, arrays):
    """Exploratory offline alignment on shared pairs at every lag, sign positive = estimate later."""
    hop = 100 if info["panel"] == "full" else 40
    shifts = np.arange(-3, 4)
    for record in np.unique(arrays["record"]):
        mask = arrays["record"] == record
        ticks = np.rint(arrays["end"][mask] * 1000 / (1024 * hop)).astype(int)
        lookup = {tick: i for i, tick in enumerate(ticks)}
        eligible = [tick for tick in ticks if all(tick + s in lookup for s in shifts)]
        if len(eligible) < 10:
            continue
        targets = arrays["target"][mask][[lookup[tick] for tick in eligible]]
        estimates = arrays["prediction"][mask]
        maes = [np.abs(targets - estimates[[lookup[tick + s] for tick in eligible]]).mean() for s in shifts]
        selected = int(min(range(len(shifts)), key=lambda i: (maes[i], abs(shifts[i]))))
        yield {**info, "record": int(record), "person": int(arrays["person"][mask][0]),
               "count": len(eligible), "lag_ms": int(shifts[selected] * hop),
               "mae_unaligned": maes[3], "mae_aligned": maes[selected]}


def summarize(people):
    samples = np.random.default_rng(4321)
    records = []
    for values, frame in people.groupby([*GROUPS, "breakdown", "level"], sort=False):
        individual = frame.groupby("person", sort=True)[list(METRICS) + ["bias"]].mean()
        first = frame.iloc[0]
        row = {**dict(zip([*GROUPS, "breakdown", "level"], values)), **{k: first[k] for k in KEYS},
               "subjects": len(individual), "seeds": frame["seed"].nunique(),
               "parameters": first["parameters"], "trainable_parameters": first["trainable_parameters"]}
        take = samples.integers(0, len(individual), size=(3000, len(individual)))
        for metric in (*METRICS, "bias"):
            vector = individual[metric].to_numpy()
            valid = vector[np.isfinite(vector)]
            if len(valid) != len(vector):
                indices = samples.integers(0, len(valid), size=(3000, len(valid))) if len(valid) else None
            else:
                indices = take
            row[metric] = valid.mean() if len(valid) else np.nan
            row[metric + "_sd"] = valid.std(ddof=1) if len(valid) > 1 else np.nan
            low, high = np.percentile(valid[indices].mean(axis=1), (2.5, 97.5)) if indices is not None else (np.nan, np.nan)
            row[metric + "_ci_low"] = low
            row[metric + "_ci_high"] = high
        records.append(row)
    return pd.DataFrame(records)


def signed_permutation(differences):
    vector = np.asarray(differences, dtype=float)
    signs = np.asarray(list(product((-1, 1), repeat=len(vector))))
    impact = signs @ vector
    return float(np.mean(np.abs(impact) >= abs(vector.sum()) - 1e-12))


def comparison(name, vector):
    delta = np.asarray(vector)
    resampled = np.random.default_rng(5118).choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    return {"contrast": name, "subjects": len(delta), "mean_difference": float(delta.mean()),
            "ci_low": float(np.percentile(resampled, 2.5)), "ci_high": float(np.percentile(resampled, 97.5)),
            "p_exact": signed_permutation(delta)}


def interaction(rows):
    matrix = rows.groupby(["person", "family", "ms"]).rmse.mean().unstack(["family", "ms"])
    n = len(matrix)
    y = matrix.to_numpy().reshape(n, rows.family.nunique(), rows.ms.nunique())
    residual = y - y.mean(axis=1, keepdims=True) - y.mean(axis=2, keepdims=True) + y.mean(axis=(1, 2), keepdims=True)
    signs = np.asarray(list(product((-1, 1), repeat=n)))
    vectors = residual.reshape(n, -1)
    observed = np.sum(vectors.sum(axis=0) ** 2)
    statistic = np.sum((signs @ vectors) ** 2, axis=1)
    return {"subjects": n, "statistic": float(observed),
            "p_exact": float(np.mean(statistic >= observed - 1e-10)),
            "between_condition_rmse_interaction_deg": float(np.sqrt(np.mean(residual.mean(axis=0) ** 2)))}


def inference(people):
    tables = {}
    main = people.query("stage == 'cross' and breakdown == 'overall'")
    test = main.groupby(["person", "family", "ms"]).rmse.mean().unstack(["family", "ms"])
    tests = []
    if test.shape == (10, 72) and test.notna().all().all():
        tables["H1"] = interaction(main)
        tables["H1_exploratory_sensitivity"] = {
            "no_1d_cnn": interaction(main.query("family != 'cnn1d'")),
            "up_to_1000_ms": interaction(main.query("ms <= 1000")),
        }
        avg = main.groupby(["person", "ms"]).rmse.mean().unstack()
        early = (avg[100] - avg[600]) / 5
        late = (avg[600] - avg[2000]) / 14
        tests.append(comparison("H2_early_minus_late_RMSE_gain_per_100ms", early - late))
    context = people.query("stage == 'context' and breakdown == 'overall'")
    modes = context.groupby(["person", "model_key"]).rmse.mean().unstack()
    delta = "full_context_mlp_800_band20_ctx_delta_100_2"
    for key in ("full_context_mlp_800_band20_ctx_full_100_0",
                "full_context_mlp_800_band20_ctx_concat_100_2",
                "full_cnn_lstm_frames_800_band20_frames_100_0"):
        if all(a in modes.columns for a in (delta, key)) and modes[[delta, key]].dropna().shape[0] == 10:
            tests.append(comparison("H5_" + delta + "_minus_" + key, modes[delta] - modes[key]))
    if delta in modes.columns:
        for family in ("mlp", "cnn1d", "lstm", "gru", "tcn", "transformer"):
            key = (family, 800)
            if key in test.columns and len(test[key].dropna()) == 10 and len(modes[delta].dropna()) == 10:
                tests.append(comparison(f"H3_context_mlp_minus_{family}_at_800ms", modes[delta] - test[key]))
    direct = people.query("stage == 'direct' and breakdown == 'overall'")
    pairs = direct.groupby(["person", "model_key", "split"]).rmse.mean().unstack("split")
    if {"loso", "record"}.issubset(pairs.columns):
        rank_loso, rank_record, order = pd.Series(dtype=float), pd.Series(dtype=float), {}
        for key, grouped in pairs.groupby("model_key"):
            if len(grouped.dropna()) == 10:
                tests.append(comparison("H4_loso_minus_record_" + key, grouped.loso - grouped.record))
                order[key] = {"loso": float(grouped.loso.mean()), "record": float(grouped.record.mean())}
        if len(order) > 1:
            rank_loso, rank_record = [rankdata([v[s] for v in order.values()]) for s in ("loso", "record")]
            tables["H4_ranking"] = {"spearman": float(np.corrcoef(rank_loso, rank_record)[0, 1]),
                                    "model_errors": order}
    for mode, frame in direct.groupby("split"):
        native = frame.loc[frame.family.isin(["ruelas", "context_mlp"])]
        native = native.groupby(["person", "family", "preprocess"]).rmse.mean().unstack(["family", "preprocess"])
        keys = [(f, p) for f in ("ruelas", "context_mlp") for p in ("band20", "ruelas")]
        if set(keys).issubset(native.columns) and native[keys].dropna().shape[0] == 10:
            cnn_change = native[("ruelas", "ruelas")] - native[("ruelas", "band20")]
            mlp_change = native[("context_mlp", "ruelas")] - native[("context_mlp", "band20")]
            tests.append(comparison(f"Exploratory_{mode}_cnn_lstm_filter_change", cnn_change))
            tests.append(comparison(f"Exploratory_{mode}_context_mlp_filter_change", mlp_change))
            tests.append(comparison(f"Exploratory_{mode}_difference_of_filter_changes", cnn_change - mlp_change))
    if tests:
        groups = {}
        for row in tests:
            groups.setdefault(row["contrast"].split("_")[0], []).append(row)
        for items in groups.values():
            order = sorted(items, key=lambda row: row["p_exact"])
            previous = 0.
            for i, row in enumerate(order):
                previous = max(previous, min(1., row["p_exact"] * (len(items) - i)))
                row["p_holm_within_hypothesis"] = previous
    tables["contrasts"] = tests
    return tables


def minimum_windows(people):
    main = people.query("stage == 'cross' and breakdown == 'overall'")
    rng = np.random.default_rng(4306)
    stats = []
    for family, rows in main.groupby("family"):
        pivot = rows.groupby(["person", "ms"]).within10.mean().unstack().reindex(columns=LENGTHS)
        if pivot.shape != (10, 12) or pivot.isna().any().any():
            continue
        values = pivot.to_numpy()
        curves = values[rng.integers(0, len(values), size=(5000, len(values)))].mean(axis=1)
        for target in TARGETS:
            reaches = values.mean(axis=0) >= target
            reached = curves >= target
            distribution = np.where(reached.any(axis=1), np.asarray(LENGTHS)[reached.argmax(axis=1)], np.inf)
            finite = distribution[np.isfinite(distribution)]
            stats.append({"family": family, "target": target,
                          "minimum_ms": LENGTHS[reaches.argmax()] if reaches.any() else None,
                          "bootstrap_rate_ever_met": len(finite) / len(distribution),
                          "conditional_bootstrap_low_ms": np.quantile(finite, .025, method="nearest") if len(finite) else None,
                          "conditional_bootstrap_high_ms": np.quantile(finite, .975, method="nearest") if len(finite) else None})
    return pd.DataFrame(stats)


def pareto(table):
    table = table.dropna(subset=["processing_median_ms"]).copy()
    if table.empty:
        return table
    pos = table[["rmse", "ms", "processing_median_ms", "trainable_parameters"]].to_numpy()
    table["pareto_efficient"] = [
        not np.any(np.all(pos <= p, axis=1) & np.any(pos < p, axis=1)) for p in pos
    ]
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", choices=("pilot", "cross", "direct", "context"),
                        default=("pilot", "cross", "direct", "context"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    people, fits, lags = [], [], []
    for stage in args.stages:
        p, f, l = person_scores(stage)
        expected = len(list(schedule(stage)))
        if not args.partial and len(f) != expected:
            raise RuntimeError(f"{stage}: {len(f)} complete, {expected} expected")
        people.extend(p)
        fits.extend(f)
        lags.extend(l)
    out = OUTPUT / ("partial_tables" if args.partial else "tables")
    out.mkdir(parents=True, exist_ok=True)
    print({stage: sum(row["stage"] == stage for row in fits) for stage in args.stages})
    people = pd.DataFrame(people)
    people.to_csv(out / "by_subject.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "by_fit.csv", index=False)
    pd.DataFrame(lags).to_csv(out / "offline_alignment.csv", index=False)
    summary = summarize(people)
    latency = OUTPUT / "costs.csv"
    if latency.is_file():
        cost = pd.read_csv(latency)
        measurements = [col for col in cost.columns if col == "model_key" or col not in summary.columns]
        summary = summary.merge(cost[measurements], on="model_key", how="left", validate="many_to_one")
        cross = summary.query("stage == 'cross' and breakdown == 'overall'")
        pareto(cross).to_csv(out / "pareto.csv", index=False)
        associations = []
        for length, frame in cross.groupby("ms"):
            if len(frame) != 6:
                continue
            associations.append({
                "history_ms": length,
                "structures": len(frame),
                "spearman_parameters_and_rmse": frame.trainable_parameters.corr(frame.rmse, method="spearman"),
                "spearman_latency_and_rmse": frame.processing_median_ms.corr(frame.rmse, method="spearman"),
            })
        pd.DataFrame(associations).to_csv(out / "cost_accuracy_associations.csv", index=False)
        columns = ["family", "base_ms", "ms", "history_actual_ms", "parameters", "trainable_parameters",
                   "checkpoint_file_bytes", "macs_per_window", "mae", "rmse", "r2", "pearson",
                   "within5", "within10", "within15", "within20", "filter_median_ms", "feature_median_ms",
                   "forward_median_ms", "processing_mean_ms", "processing_median_ms",
                   "processing_p95_ms", "processing_p99_ms", "peak_traced_python_numpy_bytes",
                   "max_sampled_process_rss_bytes"]
        cross.sort_values(["family", "ms"])[columns].to_csv(out / "main_comparison.csv", index=False)
        direct = summary.query("stage == 'direct' and breakdown == 'overall'").copy()
        arms = {("ruelas", "record"): "A", ("context_mlp", "record"): "B",
                ("ruelas", "loso"): "C", ("context_mlp", "loso"): "D"}
        direct["comparison_arm"] = [arms.get((f, split), "common_features")
                                    for f, split in zip(direct.family, direct.split)]
        direct.sort_values(["preprocess", "comparison_arm", "family"])[
            ["comparison_arm", "preprocess", "split", *columns]
        ].to_csv(out / "direct_comparison.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    minimum_windows(people).to_csv(out / "minimum_windows.csv", index=False)
    tests = inference(people)
    pd.DataFrame(tests["contrasts"]).to_csv(out / "paired_tests.csv", index=False)
    (out / "inference.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

