"""Check published experiment coverage, prediction integrity and reporting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import score
from protocol import OUTPUT, STAGES, schedule


def verify():
    path = OUTPUT / "tables"
    fits = pd.read_csv(path / "by_fit.csv")
    subjects = pd.read_csv(path / "by_subject.csv")
    summary = pd.read_csv(path / "summary.csv")
    costs = pd.read_csv(OUTPUT / "costs.csv")
    checks = {}
    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    for stage in STAGES:
        manifest = json.loads((OUTPUT / f"run_{stage}.json").read_text(encoding="utf-8"))
        required = {(spec.model_key, split, fold, seed)
                    for spec, split, fold, seed in schedule(stage)}
        subset = fits.loc[fits.stage == stage]
        existing = set(map(tuple, subset[["model_key", "split", "fold", "seed"]].to_numpy()))
        require(required == existing, f"{stage}: incomplete or unexpected fits")
        require(len(existing) == len(subset) == manifest["jobs"], f"{stage}: duplicate fit")
        for name, checksum in manifest["source_code"].items():
            path_code = Path(__file__).with_name(name)
            require(hashlib.sha256(path_code.read_bytes()).hexdigest() == checksum,
                    f"{stage}: changed source {name}")
        checks[stage] = len(subset)

    expected = {spec.model_key for stage, models in STAGES.items() if stage != "pilot" for spec in models}
    require(set(costs.model_key) == expected and len(costs) == len(expected), "Cost coverage mismatch")
    require((costs.trials >= 200).all() and (costs.warmup >= 50).all(), "Timing repetitions")
    require((costs.batch_size == 1).all() and (costs.cpu_threads == 1).all(), "Timing runtime")
    for col in ("forward", "processing", "feature", "filter"):
        require((costs[col + "_median_ms"] <= costs[col + "_p95_ms"]).all(), f"{col}: invalid P95")
        require((costs[col + "_p95_ms"] <= costs[col + "_p99_ms"]).all(), f"{col}: invalid P99")
    require((costs.macs_per_window > 0).all(), "Operation estimates must be positive")

    for (stage, key, split), data in fits.groupby(["stage", "model_key", "split"]):
        for r in data.sort_values(["fold", "seed"]).iloc[[0, -1]].itertuples():
            relative = Path(stage, key, f"{split}_{r.fold:02d}", f"seed_{r.seed}.npz")
            with np.load(OUTPUT / relative, allow_pickle=False) as pred:
                require(len(pred["target"]) == r.prediction_n, f"{relative}: prediction length")
                recalculated = score(pred["target"], pred["prediction"])
            for metric, x in recalculated.items():
                require(np.isclose(x, getattr(r, metric), equal_nan=True), f"{relative}: {metric} differs")

    main = subjects.query("stage == 'cross' and breakdown == 'overall'")
    require(main.groupby("model_key").size().eq(30).all(), "Cross-stage participant coverage")
    require(summary.query("stage == 'cross' and breakdown == 'overall'").shape[0] == 72, "Cross summary cells")
    require(pd.read_csv(path / "minimum_windows.csv").shape[0] == 30, "Threshold grid")
    require(pd.read_csv(path / "pareto.csv").shape[0] == 72, "Pareto grid")
    require(len(list((OUTPUT / "figures").glob("*.pdf"))) == 8, "Publication figures")
    checks.update(costs=len(costs), summary_conditions=72, minimum_window_cells=30, vector_figures=8)
    checks["passed"] = True
    (OUTPUT / "verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks))


if __name__ == "__main__":
    verify()

