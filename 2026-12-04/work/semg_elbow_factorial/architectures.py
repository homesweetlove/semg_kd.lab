"""Small, fixed-capacity families for matched continuous regression."""
import sys
from pathlib import Path

import torch
from torch import nn

# Reuse the existing dilated causal residual block from the distillation study.
sys.path.append(str(Path(__file__).resolve().parents[2] / "outputs" / "semg_distillation_study"))
from models import CausalBlock, FAMILIES


class ConvEncoder(nn.Module):
    def __init__(self, channels, waveform):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, 12, 9 if waveform else 3, stride=5 if waveform else 1,
                      padding=4 if waveform else 1),
            nn.ReLU(),
            nn.Conv1d(12, 16, 5 if waveform else 3, stride=4 if waveform else 1,
                      padding=2 if waveform else 1),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x.transpose(1, 2)).transpose(1, 2)


class SequenceModel(nn.Module):
    def __init__(self, family, shape):
        super().__init__()
        length, channels = shape
        self.family = family
        if family in {"mlp", "context_mlp"}:
            first, second = (128, 64) if family == "context_mlp" else (48, 24)
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(length * channels, first), nn.ReLU(),
                                         nn.Linear(first, second), nn.ReLU(), nn.Dropout(.15),
                                         nn.Linear(second, 1))
        elif family in {"lstm", "gru"}:
            self.encoder = (nn.LSTM if family == "lstm" else nn.GRU)(channels, 12, batch_first=True)
            self.head = nn.Linear(12, 1)
        elif family == "cnn1d":
            self.encoder = ConvEncoder(channels, False)
            self.head = nn.Linear(32, 1)
        elif family == "tcn":
            blocks = [CausalBlock(channels if i == 0 else 12, 12, 2 ** i) for i in range(5)]
            self.encoder = nn.Sequential(*blocks)
            self.head = nn.Linear(12, 1)
        elif family == "transformer":
            width = 12
            self.position = nn.Parameter(torch.empty(1, length, width))
            nn.init.normal_(self.position, std=.05)
            self.project = nn.Linear(channels, width)
            layer = nn.TransformerEncoderLayer(width, 2, 2 * width, dropout=.10, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.head = nn.Linear(width, 1)
        elif family in {"ruelas", "cnn_lstm_frames"}:
            self.encoder = ConvEncoder(channels, family == "ruelas")
            self.recurrent = nn.LSTM(16, 12, num_layers=2, batch_first=True)
            self.head = nn.Linear(12, 1)
        else:
            raise ValueError(family)

    def forward(self, x):
        match self.family:
            case "mlp" | "context_mlp":
                out = self.encoder(x)
            case "lstm" | "gru":
                out = self.head(self.encoder(x)[0][:, -1])
            case "cnn1d":
                seq = self.encoder(x)
                out = self.head(torch.cat([seq.mean(dim=1), seq[:, -1]], dim=-1))
            case "tcn":
                out = self.head(self.encoder(x.transpose(1, 2))[:, :, -1])
            case "transformer":
                # A single output is aligned with the end of an already past-only buffer.
                out = self.head(self.encoder(self.project(x) + self.position)[:, -1])
            case "ruelas" | "cnn_lstm_frames":
                out = self.head(self.recurrent(self.encoder(x))[0][:, -1])
        return out.squeeze(-1)


def architecture_cost(model, shape):
    """Per-window forward MACs from operation shapes. Nonlinearities are excluded."""
    macs = 0
    handles = []

    def collect(layer, inputs, output):
        nonlocal macs
        if isinstance(layer, nn.Linear):
            macs += output.numel() * layer.in_features
        elif isinstance(layer, nn.Conv1d):
            macs += output.numel() * (layer.in_channels // layer.groups) * layer.kernel_size[0]
        else:
            gates = 4 if isinstance(layer, nn.LSTM) else 3
            length = inputs[0].shape[1]
            macs += sum(length * gates * layer.hidden_size * (n + layer.hidden_size)
                        for n in [layer.input_size, *([layer.hidden_size] * (layer.num_layers - 1))])

    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d, nn.LSTM, nn.GRU)):
            handles.append(layer.register_forward_hook(collect))
    try:
        with torch.inference_mode(), torch.backends.mha.flags(enabled=False) if hasattr(torch.backends.mha, "flags") else torch.inference_mode():
            model(torch.zeros((1, *shape)))
    finally:
        for handle in handles:
            handle.remove()
    if model.family == "transformer":
        length, _ = shape
        width = model.project.out_features
        # Q/K/V and output projections bypass Linear.forward in PyTorch's attention implementation.
        macs += 4 * length * width ** 2 + 2 * length ** 2 * width
    return int(macs)

