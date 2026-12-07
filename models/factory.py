"""Model lookup by name, so a config can pick the model."""

from models.cca import CCAClassifier
from models.fusion import FusionMLP
from models.late_fusion import LateFusion

MODELS = ("fusion_mlp", "late_fusion", "cca")


def make_model(name: str, seed: int):
    if name == "fusion_mlp":
        return FusionMLP(seed=seed)
    if name == "late_fusion":
        return LateFusion(seed=seed)
    if name == "cca":
        return CCAClassifier(seed=seed)
    raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")
