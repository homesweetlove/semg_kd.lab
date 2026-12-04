"""Pre-specified comparisons and source locations for this experiment."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from data import LENGTHS, SEEDS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "outputs" / "semg_elbow_factorial"
CACHE = HERE / "cache"
DESKTOP = ROOT / "data" / "legacy"
RAW = ROOT / "data" / "toro_flex_verified"
LEGACY = DESKTOP / "toro_20_450Hz.npz"
FAMILIES = ("mlp", "cnn1d", "lstm", "gru", "tcn", "transformer")


@dataclass(frozen=True)
class Spec:
    family: str
    ms: int
    preprocess: str = "band20"
    kind: str = "frames"
    context_hop: int = 100
    lags: int = 0
    panel: str = "full"

    @property
    def group(self):
        return (100, 90, False) if self.panel == "full" else (40, 120, True)

    @property
    def model_key(self):
        return f"{self.panel}_{self.family}_{self.ms}_{self.preprocess}_{self.kind}_{self.context_hop}_{self.lags}"

    @property
    def input_key(self):
        return f"{self.panel}_{self.ms}_{self.preprocess}_{self.kind}_{self.context_hop}_{self.lags}"

    @property
    def base_ms(self):
        return self.ms - self.context_hop * self.lags if self.kind in ("ctx_delta", "ctx_concat") else self.ms


CROSS = [Spec(family, ms) for family, ms in product(FAMILIES, LENGTHS)]
PILOT = [Spec(family, 600) for family in FAMILIES]
DIRECT = [
    Spec(f, 600, p, k, 40, l, "unloaded")
    for p in ("band20", "ruelas")
    for f, k, l in (("ruelas", "raw", 0), ("context_mlp", "ctx_delta", 2))
] + [
    Spec(f, 600, "band20", k, 40, 0, "unloaded")
    for f, k in (("mlp", "frames"), ("cnn_lstm_frames", "frames"))
]
CONTEXT = [Spec("context_mlp", 600 + 100 * l, kind="ctx_delta", lags=l) for l in range(5)] + [
    Spec("context_mlp", 800, kind="ctx_full"),
    Spec("context_mlp", 800, kind="ctx_concat", lags=2),
    Spec("cnn_lstm_frames", 800),
]

STAGES = {"pilot": PILOT, "cross": CROSS, "direct": DIRECT, "context": CONTEXT}


def schedule(stage):
    if stage == "pilot":
        return ((spec, "pilot", 8, SEEDS[0]) for spec in PILOT)
    modes = ("loso", "record") if stage == "direct" else ("loso",)
    return (
        (spec, split, fold, seed)
        for spec in STAGES[stage]
        for split in modes
        for fold in (range(1, 11) if split == "loso" else range(10))
        for seed in SEEDS
    )

