"""Frozen design for the second-stage Toro audit."""
from dataclasses import dataclass
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "semg_elbow_validation"
BASE = ROOT / "outputs" / "semg_elbow_factorial"
CACHE = HERE / "cache"
sys.path.insert(0, str(HERE.parent / "semg_elbow_factorial"))
from protocol import CACHE as BASE_CACHE, RAW, LEGACY, DESKTOP, FAMILIES

@dataclass(frozen=True)
class Case:
    name: str
    study: str
    family: str
    ms: int
    source: str
    budget: int = 0
    mode: str = ""
    recipe: str = "screen"
    alignment: int = 0

def mlp(name, source, ms=800, budget=57985, mode="", recipe="bridge"):
    return Case(name, "features", "mlp", ms, source, budget, mode, recipe)

FEATURES = [
    mlp("block_small_800","block800",budget=8929),
    mlp("block_large_800","block800"),
    mlp("block_small_1000","block1000",1000,8929),
    mlp("legacy_full_small","v_full800",budget=8929),
    mlp("legacy_full","v_full800"),
    mlp("legacy_current600","v_full600",600),
    mlp("legacy_concat","v_concat"),
    mlp("legacy_delta","v_delta"),
    mlp("legacy_joint","v_joint"),
    mlp("legacy_delta_no_amplitude","v_delta",mode="no_amplitude"),
    mlp("legacy_delta_no_frequency","v_delta",mode="no_frequency"),
    mlp("legacy_delta_no_thirds","v_delta",mode="no_thirds"),
    mlp("legacy_delta_legacy_recipe","v_delta",recipe="historic"),
    mlp("legacy_delta_wider_first","v_delta",mode="136x38"),
    mlp("legacy_delta_zero_init","v_zero"),
    mlp("legacy_delta_continuous_filter","v_cont"),
    mlp("legacy_delta_angle_selected_history","v_oracle"),
]
BUDGETS = [
    Case(f"{f}_{ms}_{b}", "budget","cnn1d" if f=="cnn1d" else f,ms,f"block{ms}",b)
    for f in FAMILIES
    for ms,b in [(800,b) for b in (5000,10000,30000,60000,100000)] + [(400,10000),(1500,10000)]
]
CNN = [
    Case(f"{kind}_{ms}", "cnn","cnn1d",ms,f"block{ms}",mode=kind,recipe="bridge")
    for ms in (500,2000) for kind in ("late_mean","dilated","causal_padding")
]
RUELAS = [
    Case(name,"ruelas","ruelas",600,source,mode=mode,alignment=shift)
    for name,source,mode,shift in (
        ("band20","r_band20","",0),
        ("band15","r_band15","",0),
        ("notch_band15","r_notch_band15","",0),
        ("tkeo_band15","r_tkeo_band15","",0),
        ("notch_tkeo_band15","r_native","",0),
        ("notch_band15_tkeo","r_reorder","",0),
        ("offline_zero_phase","r_offline","",0),
        ("robust_normalization","r_native","robust",0),
        ("target_minus40","r_native","",-40),
        ("target_plus40","r_native","",40),
    )
]
STUDIES = {"features":FEATURES, "budget":BUDGETS, "cnn":CNN, "ruelas":RUELAS}
SEEDS = (42,43)

