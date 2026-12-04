"""Per-angle accuracy (LOSO, MLP + temporal context, seed 0) and per-window inference time."""
import time
from pathlib import Path

import numpy as np
import torch

import train_toro_features_mlp as feat
from eval_toro_loso_benchmark import context_features, fit_torch, mlp

OUT = Path(__file__).parent / "toro_loso_benchmark" / "per_angle.md"


def main():
    torch.set_num_threads(8)
    win = round(600 * feat.FS / 1000)
    d, s, emg, off, trial, end, _ = feat.load_windows(win)
    ang = d["window_angle_deg"].astype(np.float32)
    person = d["person"][trial]
    scale = np.ones((len(off) - 1, 2), np.float32)
    X0 = feat.build(emg, off, trial, end, np.arange(len(trial)), win, scale)
    X = context_features(X0, trial, end, 2)
    people = sorted(set(person))
    pred_all = np.zeros(len(ang), np.float32)
    nets = []
    for i, p in enumerate(people):
        te, va = person == p, person == people[(i + 1) % len(people)]
        tr = ~te & ~va
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = torch.from_numpy(((X - mu) / sd).astype(np.float32))
        torch.manual_seed(0)
        net = mlp(Z.shape[1])
        pred_all[te] = fit_torch(net, Z[tr], ang[tr], Z[va], ang[va], Z[te], 0, 200, 25)
        nets.append((net, mu, sd))
        print("fold", i + 1, flush=True)
    true_c = np.clip(np.rint(ang / 15).astype(int), 0, 6)
    pred_c = np.clip(np.rint(pred_all / 15).astype(int), 0, 6)
    err = pred_all - ang
    lines = ["| 정답 각도(클래스) | 윈도우 수 | 7칸 정확 일치 | 한 칸 이내 | RMSE(°) | MAE(°) | 평균 편향(°, 예측−실제) | ±10° 이내 |",
             "|---|---|---|---|---|---|---|---|"]
    for c in range(7):
        m = true_c == c
        lines.append(f"| {15 * c}° | {m.sum()} | {100 * (pred_c[m] == c).mean():.1f}% | "
                     f"{100 * (abs(pred_c[m] - c) <= 1).mean():.1f}% | {np.sqrt((err[m] ** 2).mean()):.2f} | "
                     f"{np.abs(err[m]).mean():.2f} | {err[m].mean():+.2f} | {100 * (np.abs(err[m]) <= 10).mean():.1f}% |")
    m = np.ones(len(ang), bool)
    lines.append(f"| 전체 | {m.sum()} | {100 * (pred_c == true_c).mean():.1f}% | {100 * (abs(pred_c - true_c) <= 1).mean():.1f}% | "
                 f"{np.sqrt((err ** 2).mean()):.2f} | {np.abs(err).mean():.2f} | {err.mean():+.2f} | {100 * (np.abs(err) <= 10).mean():.1f}% |")
    # where do the exact-class errors go? confusion rows (percent)
    conf = np.zeros((7, 7))
    for a, b in zip(true_c, pred_c):
        conf[a, b] += 1
    lines += ["", "혼동행렬 (행 = 정답, 열 = 예측, 행 기준 %)", "| 정답＼예측 | " + " | ".join(f"{15 * k}°" for k in range(7)) + " |",
              "|---|" + "---|" * 7]
    for a in range(7):
        lines.append(f"| {15 * a}° | " + " | ".join(f"{100 * conf[a, b] / conf[a].sum():.0f}" for b in range(7)) + " |")

    # ---------------- inference time
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ang), 300, replace=False)
    t0 = time.perf_counter()
    for r in idx:   # features of ONE window (600 ms, 2 channels) -- what a real-time system computes once per 100 ms hop
        feat.build(emg, off, trial, end, [r], win, scale)
    t_feat = (time.perf_counter() - t0) / len(idx)
    net, mu, sd = nets[0]
    net.eval()
    z1 = torch.from_numpy(((X[:1] - mu) / sd).astype(np.float32))
    timing = {}
    for th in (1, 8):
        torch.set_num_threads(th)
        with torch.inference_mode():
            for _ in range(200):
                net(z1)
            t0 = time.perf_counter()
            for _ in range(2000):
                net(z1)
        timing[th] = (time.perf_counter() - t0) / 2000
    torch.set_num_threads(8)
    Zb = torch.from_numpy(((X[:2000] - mu) / sd).astype(np.float32))
    with torch.inference_mode():
        t0 = time.perf_counter(); net(Zb); t_batch = (time.perf_counter() - t0) / len(Zb)
    ctx_cost = None
    t0 = time.perf_counter()
    for _ in range(200):
        context_features(X0[:50], trial[:50], end[:50], 2)
    ctx_cost = (time.perf_counter() - t0) / 200 / 50
    params = sum(p.numel() for p in net.parameters())
    lines += ["", "추론 시간 (이 PC의 CPU, 윈도우 1개 기준)", "| 항목 | 시간 |", "|---|---|",
              f"| 특징 129개 계산 (윈도우 1개, numpy) | {t_feat * 1000:.2f} ms |",
              f"| 시간 문맥 결합 (직전 윈도우 특징은 캐시 사용, 차이값 계산) | {ctx_cost * 1000:.3f} ms |",
              f"| MLP 순전파 1개, 스레드 1 | {timing[1] * 1000:.3f} ms |",
              f"| MLP 순전파 1개, 스레드 8 | {timing[8] * 1000:.3f} ms |",
              f"| MLP 순전파, 2000개 한 번에 (1개당) | {t_batch * 1000:.4f} ms |",
              f"| 모델 파라미터 수 | {params:,} |"]
    text = "\n".join(lines)
    print("\n" + text)
    OUT.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
