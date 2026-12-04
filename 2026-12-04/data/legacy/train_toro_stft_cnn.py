"""Train one PyTorch CNN on the fixed Toro 600 ms STFT split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ANGLES = tuple(range(0, 91, 15))
FS = 1024
FRAME = 128
HOP = 64


def load_split(path):
    with np.load(path, allow_pickle=False) as data:
        x = data["x"]
        y = data["y"]
        if (x.shape != (len(y), 614, 2) or not np.isin(y, ANGLES).all()
                or not np.isfinite(x).all() or int(data["fs_hz"]) != FS):
            raise ValueError(f"Unexpected Toro data in {path}")
    return torch.from_numpy(x.astype(np.float32, copy=False)), torch.from_numpy(
        (y // 15).astype(np.int64)
    )


def stft_power(x):
    # Right-align the last frame with the prediction time. No future padding.
    x = x[:, (x.shape[1] - FRAME) % HOP:]
    frames = x.unfold(1, FRAME, HOP)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    spectrum = torch.fft.rfft(frames * torch.hann_window(FRAME), dim=-1)
    hz = torch.fft.rfftfreq(FRAME, d=1 / FS)
    power = spectrum[..., (hz >= 20) & (hz <= 450)].abs().square()
    return power.clamp_min(1e-12).log().permute(0, 2, 1, 3).contiguous()


def make_model():
    return nn.Sequential(
        nn.Conv2d(2, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d((1, 2)),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 4)),
        nn.Flatten(),
        nn.Linear(32 * 2 * 4, 7),
    )


def print_model_summary(model, input_shape):
    device = next(model.parameters()).device
    label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\nDevice: {device} ({label}) | CUDA in use: {device.type == 'cuda'}")
    print(f"Input per example (channels, time frames, frequencies): {tuple(input_shape)}")
    print(model)
    print("Parameters per layer:")
    for name, layer in model.named_children():
        count = sum(p.numel() for p in layer.parameters())
        print(f"  {name} {type(layer).__name__:<18} {count:>8,}")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,} | Trainable parameters: {trainable:,}\n", flush=True)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    matrix = torch.zeros(7, 7, dtype=torch.int64)
    for x, y in loader:
        predicted = model(x.to(device)).argmax(1).cpu()
        matrix += torch.bincount(7 * y + predicted, minlength=49).reshape(7, 7)
    support = matrix.sum(dim=1)
    hit = matrix.diag()
    present = support > 0
    recall = hit[present] / support[present]
    return {
        "accuracy": float(hit.sum() / matrix.sum()),
        "balanced_accuracy": float(recall.mean()),
        "per_angle": {
            str(degree): {
                "count": int(support[i]),
                "accuracy": float(hit[i] / support[i]) if support[i] else None,
            } for i, degree in enumerate(ANGLES)
        },
        "confusion_matrix": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(r"C:\Users\user\Desktop\new\toro_600ms_minmax"))
    parser.add_argument("--out", type=Path, default=Path("toro_stft_cnn_results"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_x, train_y = load_split(args.data_dir / "train.npz")
    train_x = stft_power(train_x)
    mean = train_x.mean(dim=(0, 2), keepdim=True)
    scale = train_x.std(dim=(0, 2), keepdim=True, unbiased=False).clamp_min(1e-6)
    train = DataLoader(TensorDataset((train_x - mean) / scale, train_y),
                       batch_size=args.batch_size, shuffle=True)

    def evaluation_loader(name):
        x, y = load_split(args.data_dir / f"{name}.npz")
        return DataLoader(TensorDataset((stft_power(x) - mean) / scale, y),
                          batch_size=args.batch_size)

    validation = evaluation_loader("validation")
    model = make_model().to(device)
    print_model_summary(model, train_x.shape[1:])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_function = nn.CrossEntropyLoss()
    best = -1.0
    checkpoint = args.out / "best.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train:
            optimizer.zero_grad()
            loss = loss_function(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
        scores = evaluate(model, validation, device)
        balanced = scores["balanced_accuracy"]
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_y),
                        "validation": scores})
        print(f"Epoch {epoch:02d} | loss {history[-1]['train_loss']:.4f} | "
              f"val accuracy {scores['accuracy']:.2%} | val balanced {balanced:.2%}")
        if balanced > best:
            best = balanced
            torch.save({"weights": model.state_dict(), "mean": mean, "scale": scale,
                        "epoch": epoch, "angles": list(ANGLES),
                        "fs_hz": FS, "stft_frame": FRAME, "stft_hop": HOP}, checkpoint)

    selected = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(selected["weights"])
    test = evaluate(model, evaluation_loader("test"), device)
    report = {"best_epoch": selected["epoch"], "history": history, "test": test}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Test accuracy {test['accuracy']:.2%} | balanced {test['balanced_accuracy']:.2%}")
    for degree, score in test["per_angle"].items():
        accuracy = score["accuracy"]
        display = "N/A" if accuracy is None else f"{accuracy:.2%}"
        print(f"{degree:>2} deg | {display} | n={score['count']}")


if __name__ == "__main__":
    main()

