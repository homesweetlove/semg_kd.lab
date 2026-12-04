"""Leave-one-subject-out benchmark for continuous elbow-angle estimation from 2-ch EMG.

Every model is trained on 8 subjects, early-stopped on 1 other subject, tested on the
held-out subject (10 folds). All models regress the continuous angle; the 7-class output
is floor(angle/15), identical to the dataset labels. No per-record normalisation is used
(causal / deployable). Metrics are computed per subject, then averaged over subjects.

Models:  ridge | mlp | mlp_smooth{k} (causal moving average over the last k windows)
         wave_cnn | stft_cnn   (raw-signal CNNs; slower)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_toro_features_mlp as feat
from train_toro_stft_cnn import stft_power

FS = feat.FS


# ---------------------------------------------------------------- metrics
def metrics(pred, true):
    pred = np.clip(pred, 0, 90)
    err = pred - true
    ss_res, ss_tot = (err ** 2).sum(), ((true - true.mean()) ** 2).sum()
    # dataset labels are the NEAREST 15-degree step (class k covers (15k-7.5, 15k+7.5]), not floor
    lab, pb = np.clip(np.rint(true / 15).astype(int), 0, 6), np.clip(np.rint(pred / 15).astype(int), 0, 6)
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - ss_res / ss_tot), "r": float(np.corrcoef(pred, true)[0, 1]),
            "within10": float((np.abs(err) <= 10).mean()), "within15": float((np.abs(err) <= 15).mean()),
            "exact7": float((lab == pb).mean()), "adjacent7": float((abs(lab - pb) <= 1).mean())}


def causal_smooth(pred, trial, end, k):
    """Moving average of the last k predictions inside each trial (uses only past windows)."""
    out = pred.copy()
    for t in np.unique(trial):
        idx = np.where(trial == t)[0]
        idx = idx[np.argsort(end[idx])]
        p = pred[idx]
        c = np.cumsum(np.r_[0, p])
        n = np.arange(1, len(p) + 1)
        lo = np.maximum(n - k, 0)
        out[idx] = (c[n] - c[lo]) / (n - lo)
    return out


def context_features(X, trial, end, ctx):
    """[X_t, X_t - X_{t-1}, ..., X_t - X_{t-ctx}] using only past windows of the same trial."""
    n = len(X)
    prev = np.arange(n)
    parts = [X]
    for _ in range(ctx):
        nxt = prev.copy()
        ok = (prev > 0) & (trial[np.maximum(prev - 1, 0)] == trial[prev]) & \
             ((end[prev] - end[np.maximum(prev - 1, 0)]) <= 150)
        nxt[ok] = prev[ok] - 1          # fall back to the current window when no past window exists
        prev = nxt
        parts.append(X - X[prev])
    return np.concatenate(parts, axis=1)


# ---------------------------------------------------------------- models
def fit_torch(net, Xtr, ytr, Xva, yva, Xte, seed, epochs, patience, lr=1e-3, bs=128, wd=1e-2):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    ytr_t = torch.from_numpy(ytr / 90)
    pred = lambda X: np.concatenate([np.clip(net(X[i:i + 512]).squeeze(1).numpy() * 90, 0, 90)
                                     for i in range(0, len(X), 512)])
    best, stale, state = 1e9, 0, None
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(ytr_t), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            nn.functional.smooth_l1_loss(net(Xtr[b]).squeeze(1), ytr_t[b], beta=0.05).backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            mae = np.abs(pred(Xva) - yva).mean()
        if mae < best:
            best, stale, state = mae, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.inference_mode():
        return pred(Xte)


def mlp(n_in):
    return nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))


def wave_cnn():
    return nn.Sequential(nn.Conv1d(2, 16, 9, padding=4), nn.ReLU(), nn.MaxPool1d(4),
                         nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(4),
                         nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(4),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))


def stft_cnn():
    return nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d((1, 2)),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 4)),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))


def ridge_fit_predict(Xtr, ytr, Xva, yva, Xte):
    best = None
    A = np.c_[Xtr, np.ones(len(Xtr))]
    for alpha in (0.1, 1, 10, 100, 1000):
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ ytr)
        mae = np.abs(np.clip(np.c_[Xva, np.ones(len(Xva))] @ w, 0, 90) - yva).mean()
        if best is None or mae < best[0]:
            best = (mae, w)
    return np.clip(np.c_[Xte, np.ones(len(Xte))] @ best[1], 0, 90)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="ridge,mlp", help="comma list: ridge,mlp,wave_cnn,stft_cnn")
    ap.add_argument("--window-ms", type=int, default=600)
    ap.add_argument("--smooth", default="3,5,10", help="causal smoothing lengths applied to mlp")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=2, help="past windows used by mlp_ctx")
    ap.add_argument("--cnn-epochs", type=int, default=60)
    ap.add_argument("--cnn-patience", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("toro_loso_benchmark"))
    args = ap.parse_args()
    torch.set_num_threads(8)
    win = round(args.window_ms * FS / 1000)
    d, s, emg, off, trial, end, _ = feat.load_windows(win)
    ang = d["window_angle_deg"].astype(np.float32)
    person = d["person"][trial]
    allidx = np.arange(len(trial))
    scale = np.ones((len(off) - 1, 2), np.float32)
    models = args.models.split(",")
    smooth = [int(k) for k in args.smooth.split(",")] if args.smooth else []
    t0 = time.time()
    Xf = feat.build(emg, off, trial, end, allidx, win, scale) if {"ridge", "mlp", "mlp_ctx"} & set(models) else None
    if {"wave_cnn", "stft_cnn"} & set(models):
        raw = np.stack([emg[off[trial[r]] + end[r] - win + 1: off[trial[r]] + end[r] + 1] for r in allidx]
                       ).astype(np.float32)
    print(f"features ready in {time.time() - t0:.0f}s | windows {len(allidx)} | models {models}", flush=True)

    people = sorted(set(person))
    results = {}   # name -> list of per-subject metric dicts (mean over seeds)

    def record(name, subj, per_seed):
        row = {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]} | {"subject": subj}
        results.setdefault(name, []).append(row)

    for i, p in enumerate(people):
        te, va = person == p, person == people[(i + 1) % len(people)]
        tr = ~te & ~va
        y_te = ang[te]
        t1 = time.time()
        if "ridge" in models:
            mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6
            z = lambda a: (a - mu) / sd
            record("ridge", p, [metrics(ridge_fit_predict(z(Xf[tr]), ang[tr], z(Xf[va]), ang[va], z(Xf[te])), y_te)])
        if "mlp" in models:
            mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6
            z = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
            preds = []
            for sd_ in range(args.seeds):
                torch.manual_seed(sd_)
                preds.append(fit_torch(mlp(Xf.shape[1]), z(Xf[tr]), ang[tr], z(Xf[va]), ang[va], z(Xf[te]),
                                       sd_, epochs=200, patience=25))
            record("mlp", p, [metrics(q, y_te) for q in preds])
            for k in smooth:
                record(f"mlp_smooth{k}", p, [metrics(causal_smooth(q, trial[te], end[te], k), y_te) for q in preds])
        if "mlp_ctx" in models:
            # causal context: features of the previous `ctx` windows (same trial, <=150 samples apart)
            Xc = context_features(Xf, trial, end, args.ctx)
            mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
            z = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
            preds = []
            for sd_ in range(args.seeds):
                torch.manual_seed(sd_)
                preds.append(fit_torch(mlp(Xc.shape[1]), z(Xc[tr]), ang[tr], z(Xc[va]), ang[va], z(Xc[te]),
                                       sd_, epochs=200, patience=25))
            record("mlp_ctx", p, [metrics(q, y_te) for q in preds])
        for name, builder in (("wave_cnn", wave_cnn), ("stft_cnn", stft_cnn)):
            if name not in models:
                continue
            if name == "wave_cnn":
                prep = lambda a: torch.from_numpy(a).transpose(1, 2).contiguous()
                m_, s_ = raw[tr].mean((0, 1)), raw[tr].std((0, 1))
                z = lambda a: prep((a - m_) / s_)
            else:
                ptr = stft_power(torch.from_numpy(raw[tr]))
                mu_s = ptr.mean(dim=(0, 2), keepdim=True)
                sd_s = ptr.std(dim=(0, 2), keepdim=True, unbiased=False).clamp_min(1e-6)
                z = lambda a: (stft_power(torch.from_numpy(a)) - mu_s) / sd_s
            Xtr_, Xva_, Xte_ = z(raw[tr]), z(raw[va]), z(raw[te])
            preds = []
            for sd_ in range(max(1, args.seeds // 3)):
                torch.manual_seed(sd_)
                preds.append(fit_torch(builder(), Xtr_, ang[tr], Xva_, ang[va], Xte_, sd_,
                                       epochs=args.cnn_epochs, patience=args.cnn_patience))
            record(name, p, [metrics(q, y_te) for q in preds])
        last = {k: round(v[-1]["rmse"], 1) for k, v in results.items() if k in ("ridge", "mlp", "mlp_ctx", "wave_cnn", "stft_cnn")}
        print(f"fold {i + 1}/10 {p:>7} ({time.time() - t1:.0f}s) RMSE {last}", flush=True)

    keys = ["rmse", "mae", "r2", "r", "within10", "within15", "exact7", "adjacent7"]
    summary = {}
    print("\nmodel            " + " ".join(f"{k:>14}" for k in keys))
    for name, rows in results.items():
        summary[name] = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))}
                         for k in keys}
        print(f"{name:<16} " + " ".join(f"{summary[name][k]['mean']:>8.3f}±{summary[name][k]['std']:.2f}" for k in keys))
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(models)
    (args.out / f"loso_{tag}.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "summary": summary, "per_subject": results}, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
