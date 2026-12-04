"""Verified Toro recordings, exact signal horizons and fixed evaluation grids."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

FS = 1024
LENGTHS = (100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1500, 2000)
SEEDS = (42, 43, 44)
Bandpass = butter(4, (20, 450), btype="bandpass", fs=FS, output="sos")
RemusBandpass = butter(4, (15, 350), btype="bandpass", fs=FS, output="sos")
RemusNotch = tf2sos(*iirnotch(60, 30, FS))


@dataclass
class Record:
    name: str
    person: int
    load: int
    emg: np.ndarray
    angle: np.ndarray


def read_records(source, legacy):
    receipt = json.loads((source / "receipt.json").read_text(encoding="utf-8"))
    expected = {}
    for linear_name, proof in receipt["entries"].items():
        expected[Path(linear_name).stem] = proof["sha256"]
    records = []
    with np.load(legacy, allow_pickle=False) as old:
        for i, old_name in enumerate(old["trial"]):
            name = old_name.split("/")[-1]
            path = source / (name + ".txt")
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected[name]:
                raise ValueError(f"Source checksum mismatch: {name}")
            values = np.loadtxt(path, dtype=np.float32, usecols=(0, 1, 4))
            start, end = old["angle_offsets"][i:i + 2]
            np.testing.assert_array_equal(values[:, 2], old["angle_deg"][start:end])
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid input values: {name}")
            person, _, _, load = name.split("_")
            records.append(Record(name, int(person), int(load), values[:, :2], values[:, 2]))
    assert len(records) == len(expected) == 60
    assert {r.person for r in records} == set(range(1, 11))
    return records


def samples(ms):
    return round(ms * FS / 1000)


def make_index(records, hop, upper_angle, no_load):
    """Build the input schedule from recording length only, then choose scoring rows."""
    result = []
    for record_id, record in enumerate(records):
        if no_load and record.load:
            continue
        ticks = np.arange((3000 + hop - 1) // hop, len(record.angle) * 1000 // (hop * FS) + 1)
        ends = ticks * hop * FS // 1000
        ends = ends[ends < len(record.angle)]
        angles = record.angle[ends]
        keep = (angles >= 0) & (angles <= upper_angle)
        count = int(keep.sum())
        if count:
            result.append(np.column_stack((np.full(count, record_id), ends[keep],
                                           np.full(count, record.person), np.full(count, record.load),
                                           angles[keep])))
    return np.concatenate(result, axis=0)


def extract_wave(record, ends, n):
    starts = ends + 1 - n
    if (starts < 0).any() or (ends >= len(record.emg)).any():
        raise ValueError("History crosses a record boundary")
    return record.emg[starts[:, None] + np.arange(n)]


def filter_segment(wave, variant):
    """Causal filters reset per input buffer, limiting dependency to this exact window."""
    # Initialize from the first value available inside each window to avoid a DC startup transient.
    def apply(sos, signal):
        zi = sosfilt_zi(sos)[:, None, :, None] * signal[None, :, :1, :]
        return sosfilt(sos, signal, axis=1, zi=zi)[0]

    if variant == "band20":
        filtered = apply(Bandpass, wave)
    elif variant == "ruelas":
        notch = apply(RemusNotch, wave)
        energy = np.zeros_like(notch)
        # TKEO at i-1 becomes available at i when both neighbors have arrived.
        energy[:, 2:] = notch[:, 1:-1] ** 2 - notch[:, :-2] * notch[:, 2:]
        filtered = apply(RemusBandpass, energy)
    else:
        raise ValueError(variant)
    return filtered.astype(np.float32)


def framed(wave, ms):
    """Summarize adjacent ~50 ms segments with four time-domain features per channel."""
    edges = np.linspace(0, wave.shape[1], num=ms // 50 + 1, dtype=int)
    sizes = np.diff(edges)[None, :, None]
    starts = edges[:-1]
    eps = 1e-8
    reduce = lambda x: np.add.reduceat(x, starts, axis=1)
    previous = np.concatenate((wave[:, :1], wave[:, :-1]), axis=1)
    step = np.abs(wave - previous)
    crossing = np.signbit(wave) != np.signbit(previous)
    step[:, starts] = 0
    crossing[:, starts] = False
    return np.concatenate((
        np.log(np.sqrt(reduce(wave * wave) / sizes) + eps),
        np.log(reduce(np.abs(wave)) / sizes + eps),
        np.log(reduce(step) / sizes + eps),
        reduce(crossing) / sizes,
    ), axis=-1).astype(np.float32)


def legacy_features(frame, segment_function):
    third = frame.shape[1] // 3
    pieces = [segment_function(frame)]
    pieces.extend(segment_function(frame[:, i * third:(i + 1) * third]) for i in range(3))
    ratio = frame[:, :, :1].std(1) / (frame[:, :, 1:].std(1) + 1e-8)
    return np.concatenate([*pieces, np.log(ratio + 1e-8)], axis=1).astype(np.float32)


def represent(wave, kind, ms, hop, lag_count=0, segment_function=None):
    if kind == "raw":
        return wave
    if kind == "frames":
        return framed(wave, ms)
    if kind.startswith("ctx"):
        if segment_function is None:
            raise ValueError("Legacy feature function is required")
        if kind == "ctx_full":
            return legacy_features(wave, segment_function)[:, None, :]
        n = wave.shape[1] - samples(lag_count * hop)
        current = legacy_features(wave[:, -n:], segment_function)
        parts = [current]
        for i in range(1, lag_count + 1):
            end = wave.shape[1] - samples(i * hop)
            previous = legacy_features(wave[:, end - n:end], segment_function)
            parts.append(previous if kind == "ctx_concat" else current - previous)
        return np.concatenate(parts, axis=1)[:, None, :]
    raise ValueError(kind)


def build(records, index, spec, segment_function):
    n = samples(spec.ms)
    result = None
    for i in np.unique(index[:, 0]).astype(int):
        rows = np.flatnonzero(index[:, 0] == i)
        for batch in np.array_split(rows, (len(rows) + 191) // 192):
            wave = extract_wave(records[i], index[batch, 1].astype(int), n)
            wave = filter_segment(wave, spec.preprocess)
            features = represent(wave, spec.kind, spec.ms, spec.context_hop, spec.lags, segment_function)
            if result is None:
                result = np.empty((len(index), *features.shape[1:]), dtype=np.float32)
            result[batch] = features
    if result is None or not np.isfinite(result).all():
        raise ValueError("Non-finite or empty input")
    return result


def record_folds(records):
    """Ten disjoint test sets, two whole unloaded records per test set."""
    rng = np.random.default_rng(2603)
    train_named = rng.permutation([i for i, r in enumerate(records) if not r.load and "_train_" in r.name])
    test_named = rng.permutation([i for i, r in enumerate(records) if not r.load and "_test_" in r.name])
    groups = np.column_stack((train_named, test_named))
    return {i: (groups[[(i + 1) % 10, (i + 2) % 10]].ravel(), groups[i]) for i in range(10)}


def masks(index, split, fold, groups):
    if split in {"loso", "pilot"}:
        val_id = fold % 10 + 1
        test = index[:, 2] == fold
        validation = index[:, 2] == val_id
    else:
        validation_ids, test_ids = groups[fold]
        test = np.isin(index[:, 0], test_ids)
        validation = np.isin(index[:, 0], validation_ids)
    train = ~(test | validation)
    units = index[:, 2 if split in {"loso", "pilot"} else 0]
    unit_sets = [set(units[m]) for m in (train, validation, test)]
    assert all(unit_sets) and sum(map(len, unit_sets)) == len(set.union(*unit_sets))
    assert tuple(map(len, unit_sets)) == ((8, 1, 1) if split in {"loso", "pilot"} else (14, 4, 2))
    return train, validation, test

