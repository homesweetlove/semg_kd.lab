"""Toro 7-class angle (regress-then-bin by default): per-record normalisation + hand-crafted EMG features + small MLP.

Uses the same fixed 7:2:1 split as the CNN scripts. Compares --norm none|record
so the effect of per-record normalisation is measured, not assumed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
FS = 1024
BANDS = [(20, 50), (50, 100), (100, 150), (150, 250), (250, 450)]


def load_windows(win):
    d = np.load(ROOT / "toro_20_450Hz.npz")
    s = np.load(ROOT / "toro_split_721" / "split_indices.npz")
    emg, off = d["emg"], d["emg_offsets"]
    trial, end = d["window_trial"], d["window_end_sample"]
    y = (d["window_target_deg"].astype(np.int64)) // 15
    return d, s, emg, off, trial, end, y


def record_scale(emg, off, norm):
    """Per-record, per-channel RMS (offline calibration) or 1."""
    n = len(off) - 1
    if norm == "none":
        return np.ones((n, 2), np.float32)
    return np.stack([np.sqrt((emg[off[i]:off[i + 1]] ** 2).mean(0)) for i in range(n)]).astype(np.float32)


def seg_features(x):
    """x: (N, T, 2) -> (N, F) features for one segment."""
    n, t, _ = x.shape
    eps = 1e-8
    f = []
    f.append(np.log(np.sqrt((x ** 2).mean(1)) + eps))            # log RMS
    f.append(np.log(np.abs(x).mean(1) + eps))                    # log MAV
    dx = np.diff(x, axis=1)
    f.append(np.log(np.abs(dx).sum(1) / t + eps))                # log waveform length
    f.append((np.sign(x[:, 1:]) * np.sign(x[:, :-1]) < 0).mean(1))  # zero-crossing rate
    f.append(((dx[:, 1:] * dx[:, :-1]) < 0).mean(1))             # slope-sign-change rate
    spec = np.abs(np.fft.rfft(x * np.hanning(t)[None, :, None], axis=1)) ** 2
    hz = np.fft.rfftfreq(t, 1 / FS)
    bp = np.stack([spec[:, (hz >= lo) & (hz < hi)].sum(1) for lo, hi in BANDS], 1)  # (N,B,2)
    tot = bp.sum(1, keepdims=True) + eps
    f.append(np.log(bp + eps).reshape(n, -1))                    # log band power
    f.append((bp / tot).reshape(n, -1))                          # relative band power
    f.append((spec * hz[None, :, None]).sum(1) / (spec.sum(1) + eps))  # mean frequency
    return np.concatenate(f, axis=1)


def build(emg, off, trial, end, idx, win, scale):
    x = np.stack([emg[off[trial[r]] + end[r] - win + 1: off[trial[r]] + end[r] + 1] / scale[trial[r]]
                  for r in idx]).astype(np.float32)
    third = win // 3
    parts = [seg_features(x)] + [seg_features(x[:, i * third:(i + 1) * third]) for i in range(3)]
    ratio = x[:, :, :1].std(1) / (x[:, :, 1:].std(1) + 1e-8)  # biceps/triceps level ratio
    return np.concatenate(parts + [np.log(ratio + 1e-8)], axis=1).astype(np.float32)


def metrics(pred, y):
    c = np.bincount(7 * y + pred, minlength=49).reshape(7, 7)
    sup = c.sum(1)
    return {"accuracy": float(np.trace(c) / c.sum()),
            "within_1": float(sum(c[i, j] for i in range(7) for j in range(7) if abs(i - j) <= 1) / c.sum()),
            "mae_deg": float(np.abs(pred - y).mean() * 15),
            "balanced_accuracy": float(np.mean(np.diag(c)[sup > 0] / sup[sup > 0])),
            "per_angle": {str(15 * i): float(c[i, i] / sup[i]) for i in range(7) if sup[i]},
            "confusion_matrix": c.tolist()}


def run_regress(args, seed, xtr, atr, xva, ava, xte, ate):
    """Regress the continuous angle, then bin to 15-degree classes (floor, like the labels)."""
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    t = lambda a: torch.from_numpy((a - mu) / sd)
    Xtr, Xva, Xte = t(xtr), t(xva), t(xte)
    Atr = torch.from_numpy(atr / 90)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Dropout(args.dropout),
                          nn.Linear(128, 64), nn.ReLU(), nn.Dropout(args.dropout), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, stale = 1e9, None, 0
    pred = lambda X: np.clip(model(X).squeeze(1).numpy() * 90, 0, 90)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Atr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            nn.functional.smooth_l1_loss(model(Xtr[b]).squeeze(1), Atr[b], beta=0.05).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            mae = np.abs(pred(Xva) - ava).mean()
        if mae < best:
            best, stale = mae, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    out = []
    with torch.inference_mode():
        for X, a in ((Xva, ava), (Xte, ate)):
            m = metrics(np.clip(np.rint(pred(X) / 15).astype(np.int64), 0, 6),
                        np.clip(np.rint(a / 15).astype(np.int64), 0, 6))   # dataset labels = nearest 15-deg step
            m["mae_deg"] = float(np.abs(pred(X) - a).mean())
            out.append(m)
    return out[0], out[1], epoch


def run(args, seed, xtr, ytr, xva, yva, xte, yte):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    t = lambda a: torch.from_numpy((a - mu) / sd)
    Xtr, Xva, Xte = t(xtr), t(xva), t(xte)
    Ytr = torch.from_numpy(ytr)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Dropout(args.dropout),
                          nn.Linear(128, 64), nn.ReLU(), nn.Dropout(args.dropout), nn.Linear(64, 7))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, stale = -1, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Ytr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xtr[b]), Ytr[b], label_smoothing=0.05).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            m = metrics(model(Xva).argmax(1).numpy(), yva)
        if m["balanced_accuracy"] > best:
            best, stale = m["balanced_accuracy"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    with torch.inference_mode():
        return (metrics(model(Xva).argmax(1).numpy(), yva), metrics(model(Xte).argmax(1).numpy(), yte), epoch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window-ms", type=int, default=600)
    p.add_argument("--norm", choices=["none", "record"], default="record")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--mode", choices=["classify", "regress"], default="regress")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    torch.set_num_threads(8)
    win = round(args.window_ms * FS / 1000)
    d, s, emg, off, trial, end, y = load_windows(win)
    scale = record_scale(emg, off, args.norm)
    X = {k: build(emg, off, trial, end, s[k], win, scale) for k in ("train", "validation", "test")}
    Y = {k: y[s[k]] for k in X}
    A = {k: d["window_angle_deg"][s[k]].astype(np.float32) for k in X}
    print(f"norm={args.norm} window={args.window_ms}ms features={X['train'].shape[1]}", flush=True)
    vals, tests = [], []
    for seed in range(args.seeds):
        if args.mode == "regress":
            v, t, ep = run_regress(args, seed, X["train"], A["train"], X["validation"], A["validation"],
                                   X["test"], A["test"])
        else:
            v, t, ep = run(args, seed, X["train"], Y["train"], X["validation"], Y["validation"], X["test"], Y["test"])
        vals.append(v); tests.append(t)
        print(f"seed {seed} stop@{ep} | val acc {v['accuracy']:.3f} | test acc {t['accuracy']:.3f} "
              f"±1 {t['within_1']:.3f} MAE {t['mae_deg']:.1f}°", flush=True)
    for name, r in (("validation", vals), ("test", tests)):
        print(f"{name}: acc {np.mean([m['accuracy'] for m in r]):.3f}±{np.std([m['accuracy'] for m in r]):.3f} | "
              f"bal {np.mean([m['balanced_accuracy'] for m in r]):.3f} | "
              f"±1 {np.mean([m['within_1'] for m in r]):.3f} | MAE {np.mean([m['mae_deg'] for m in r]):.1f}°")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "metrics.json").write_text(json.dumps({"args": vars(args) | {"out": str(args.out)},
                                                           "validation": vals, "test": tests}, indent=1))


if __name__ == "__main__":
    main()
