"""Batch-one CPU timing outside the training run, using trained checkpoints."""
import argparse
from dataclasses import asdict
import json
import os
import platform
import sys
from time import perf_counter_ns
import tracemalloc

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import psutil
import torch

from architectures import SequenceModel, architecture_cost
from data import filter_segment, extract_wave, read_records, represent, samples
from protocol import CROSS, DESKTOP, DIRECT, LEGACY, OUTPUT, RAW, CONTEXT

sys.path.append(str(DESKTOP))
from train_toro_features_mlp import seg_features


def checkpoint_for(stage, spec):
    folder = OUTPUT / stage / spec.model_key / "loso_01"
    return folder / "seed_42.pt", folder / "seed_42.npz"


def timed_inference(model, wave, spec, mu, sd):
    start = perf_counter_ns()
    filtered = filter_segment(wave, spec.preprocess)
    end_filter = perf_counter_ns()
    x = represent(filtered, spec.kind, spec.ms, spec.context_hop, spec.lags, seg_features)
    end_feature = perf_counter_ns()
    tensor = torch.from_numpy(np.ascontiguousarray((x - mu) / sd))
    end_norm = perf_counter_ns()
    prediction = model(tensor).item() * spec.group[1]
    end_model = perf_counter_ns()
    return prediction, (
        end_filter - start, end_feature - end_filter, end_norm - end_feature,
        end_model - end_norm, end_model - start,
    )


@torch.inference_mode()
def benchmark(stage, spec, record, repetitions, warmup, synthetic_weights=False):
    n = samples(spec.ms)
    starts = np.linspace(4 * 1024, len(record.emg) - 1, repetitions + warmup).astype(int)
    windows = extract_wave(record, starts, n)
    checkpoint, predictions = checkpoint_for(stage, spec)
    if synthetic_weights:
        features = represent(filter_segment(windows[:1], spec.preprocess), spec.kind, spec.ms,
                             spec.context_hop, spec.lags, seg_features)
        shape = features.shape[1:]
        mu, sd = np.zeros(shape[-1], dtype=np.float32), np.ones(shape[-1], dtype=np.float32)
    else:
        with np.load(predictions) as state:
            mu, sd = state["mean"], state["std"]
        shape = represent(filter_segment(windows[:1], spec.preprocess), spec.kind, spec.ms,
                          spec.context_hop, spec.lags, seg_features).shape[1:]
    model = SequenceModel(spec.family, shape).eval()
    if not synthetic_weights:
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    macs = architecture_cost(model, shape)
    times = []
    outputs = []
    for i in range(len(windows)):
        prediction, stages = timed_inference(model, windows[i:i + 1], spec, mu, sd)
        outputs.append(prediction)
        if i >= warmup:
            times.append(stages)
    assert np.isfinite(outputs).all()

    # Separate from the measured latency loop. Python/NumPy tracing only, and
    # observed process working set, including the Python and Torch runtimes.
    rss = psutil.Process().memory_info().rss
    tracemalloc.start()
    for i in range(min(20, len(windows))):
        timed_inference(model, windows[i:i + 1], spec, mu, sd)
        rss = max(rss, psutil.Process().memory_info().rss)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    values = np.asarray(times, dtype=np.float64) / 1e6
    result = {**asdict(spec), "model_key": spec.model_key, "trials": repetitions,
              "warmup": warmup, "cpu_threads": torch.get_num_threads(), "batch_size": 1,
              "macs_per_window": macs, "parameter_payload_bytes": sum(
                  param.numel() * param.element_size() for param in model.parameters()),
              "checkpoint_file_bytes": checkpoint.stat().st_size if not synthetic_weights else None,
              "peak_traced_python_numpy_bytes": peak, "max_sampled_process_rss_bytes": rss,
              "source_record": record.name, "history_samples": n, "history_actual_ms": 1000 * n / 1024}
    for label, column in zip(("filter", "feature", "normalize", "forward", "processing"), values.T):
        result.update({label + "_mean_ms": float(column.mean()), label + "_median_ms": float(np.median(column)),
                       label + "_p95_ms": float(np.percentile(column, 95)), label + "_p99_ms": float(np.percentile(column, 99))})
    return result


def main():
    argp = argparse.ArgumentParser()
    argp.add_argument("--smoke", action="store_true")
    argp.add_argument("--partial", action="store_true")
    args = argp.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Index 2 is excluded from calibration only if it is a test/val subject.
    # Person 3 is in training for the selected first LOSO checkpoint.
    records = read_records(RAW, LEGACY)
    record = max((r for r in records if r.person == 3 and not r.load), key=lambda r: len(r.emg))
    pairs = {spec.model_key: (stage, spec) for stage, group in
             (("cross", CROSS), ("direct", DIRECT), ("context", CONTEXT)) for spec in group}
    if args.smoke:
        selection = [pair for pair in pairs.values() if pair[1].ms == 600 and
                     pair[1].family in {"tcn", "transformer", "ruelas", "context_mlp"}][:6]
    else:
        selection = list(pairs.values())
    results = []
    for stage, spec in selection:
        if args.partial and not checkpoint_for(stage, spec)[0].is_file():
            continue
        result = benchmark(stage, spec, record, 5 if args.smoke else 240, 3 if args.smoke else 60, args.smoke)
        results.append(result)
        if args.smoke:
            print(spec.model_key, result["macs_per_window"], flush=True)
    path = OUTPUT / ("cost_smoke.csv" if args.smoke else "costs_partial.csv" if args.partial else "costs.csv")
    pd.DataFrame(results).to_csv(path, index=False)
    if not args.smoke and not args.partial:
        (OUTPUT / "cost_environment.json").write_text(json.dumps({
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "threads": 1,
            "dtype": "float32", "batch": 1, "test_record_exposure": "training subject of profiled LOSO checkpoint",
            "timing_subject": record.person, "number_of_conditions": len(results),
            "includes": ["causal filter reset in available buffer", "features", "normalization", "model to scalar"],
            "excludes": ["window copying already done", "signal acquisition", "sensor and actuation", "GPU"],
        }, indent=2), encoding="utf-8")
    print(f"{len(results)} timed configurations", flush=True)


if __name__ == "__main__":
    main()

