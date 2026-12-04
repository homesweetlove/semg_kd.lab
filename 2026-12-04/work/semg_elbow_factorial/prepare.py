"""Prepare feature caches and record checks before any test prediction."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

from data import build, filter_segment, make_index, masks, read_records, record_folds
from protocol import CACHE, DESKTOP, LEGACY, OUTPUT, RAW, STAGES

sys.path.append(str(DESKTOP))
from train_toro_features_mlp import seg_features


def save(path, x):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, x, allow_pickle=False)
    tmp.replace(path)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = read_records(RAW, LEGACY)
    rng = np.random.default_rng(217)
    source = np.stack([r.emg[2750:3500] for r in records[:3]])
    for method in ("band20", "ruelas"):
        tampered = source.copy()
        tampered[:, 603:] += rng.normal(0, 100, tampered[:, 603:].shape)
        np.testing.assert_array_equal(filter_segment(source, method)[:, :603],
                                      filter_segment(tampered, method)[:, :603])

    groups = record_folds(records)
    specs = {s.input_key: s for stage in STAGES.values() for s in stage}
    by_panel = {}
    for spec in specs.values():
        if spec.panel not in by_panel:
            by_panel[spec.panel] = make_index(records, *spec.group)
    with np.load(LEGACY, allow_pickle=False) as old:
        legacy_labels = {(int(i), int(end)): label for i, end, label in
                         zip(old["window_trial"], old["window_end_sample"], old["window_angle_deg"])}
        new_labels = {(int(i), int(end)): label for i, end, _, _, label in by_panel["full"]}
    common_keys = legacy_labels.keys() & new_labels.keys()
    # The old targets interpolate to the nominal grid. This run uses the IMU
    # sample at the exact raw end index, without interpolation into the future.
    grid_audit = {
        "legacy_rows": len(legacy_labels), "new_rows": len(new_labels),
        "shared_rows": len(common_keys),
        "legacy_only": len(legacy_labels.keys() - new_labels.keys()),
        "new_only": len(new_labels.keys() - legacy_labels.keys()),
        "target_mae_deg_shared": float(np.mean([abs(legacy_labels[k] - new_labels[k]) for k in common_keys])),
    }
    assert len(common_keys) > .99 * len(legacy_labels)
    for panel, rows in by_panel.items():
        for fold in range(1, 11):
            masks(rows, "loso", fold, groups)
        if panel == "unloaded":
            for fold in groups:
                masks(rows, "record", fold, groups)
        save(CACHE / (panel + "_index.npy"), rows)

    receipt = json.loads((RAW / "receipt.json").read_text(encoding="utf-8"))
    payload = {
        "source": str(RAW),
        "url": receipt["source"],
        "source_receipt_sha256": sha256((RAW / "receipt.json").read_bytes()).hexdigest(),
        "legacy_sha256": sha256(LEGACY.read_bytes()).hexdigest(),
        "records": [r.name for r in records],
        "raw_sha256_checked": len(records),
        "matching_record_angles": True,
        "fixed_100ms_0to90_grid_comparison": grid_audit,
        "causal_filter_prefix_invariance": True,
        "panels": {k: len(v) for k, v in by_panel.items()},
        "record_folds": {key: {"validation": val.tolist(), "test": test.tolist()}
                         for key, (val, test) in groups.items()},
        "input_specs": [asdict(s) for s in specs.values()],
    }
    manifest = OUTPUT / "data_audit.json"
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # All cached inputs are rebuilt on an explicit prepare invocation.
    priority = ("full_600", "unloaded")
    ordered = sorted(specs.items(), key=lambda item: next((i for i, p in enumerate(priority)
                                                           if item[0].startswith(p)), 2))
    for key, spec in ordered:
        x = build(records, by_panel[spec.panel], spec, seg_features)
        save(CACHE / (key + ".npy"), x)
        print(key, x.shape, flush=True)


if __name__ == "__main__":
    main()

