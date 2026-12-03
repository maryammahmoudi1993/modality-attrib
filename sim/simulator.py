"""Linear two-modality simulator with a target latent and a batch latent.

Generative model (per cohort, with s = 2y - 1 in {-1, +1}):

    y  ~ Bernoulli(0.5)
    b  = shift + rho * s + sqrt(1 - rho^2) * eps_b          (batch latent)
    X1 = beta1 * s * u1 + noise                             (biology only)
    X2 = beta2 * s * u2 + alpha * b * v2 + noise            (biology + batch)

``alpha`` is how strongly modality 2 depends on batch. ``rho`` is how strongly
batch is associated with the label inside a cohort. Cohorts:

    A' : reference cohort, batch-label association rho
    B  : second cohort with the same generative parameters (fresh draw)
    C  : held-out cohort, batch mean moved by ``shift`` and association
         weakened to ``rho_c``

Directions u1, u2, v2 are unit vectors drawn once per config and shared by all
cohorts. Which direction v2 points in (aligned with u2, orthogonal to it, ...)
is a confounder-injection decision and belongs to stage 2; here it is a plain
random direction.
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from common.repro import spawn_rngs
from confound.inject import KINDS, batch_direction, proxy_signal

COHORTS = ("A_prime", "B", "C")

# Stream names are positional (see spawn_rngs): append new names at the end.
_STREAMS = ["directions", "A_prime", "B", "C", "confound"]


@dataclass(frozen=True)
class SimConfig:
    seed: int
    n_per_cohort: int = 2000
    d1: int = 20
    d2: int = 20
    beta1: float = 1.0  # biological signal strength, modality 1
    beta2: float = 0.5  # biological signal strength, modality 2
    alpha: float = 0.0  # dependence of modality 2 on batch
    rho: float = 0.8  # batch-label association in A' and B
    rho_c: float = 0.0  # batch-label association in C
    shift: float = 2.0  # batch mean shift in C
    noise: float = 1.0
    confounder: str = "random"  # see confound.inject.KINDS
    proxy_corr: float = 0.5  # only used when confounder == "proxy"

    def __post_init__(self):
        if type(self.seed) is not int:
            raise ValueError("seed must be an int")
        if self.n_per_cohort < 2:
            raise ValueError("n_per_cohort must be at least 2")
        if self.d1 < 1 or self.d2 < 1:
            raise ValueError("d1 and d2 must be positive")
        for name in ("rho", "rho_c"):
            if not -1.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [-1, 1]")
        if self.noise <= 0:
            raise ValueError("noise must be positive")
        if self.confounder not in KINDS:
            raise ValueError(f"confounder must be one of {KINDS}")
        if not 0.0 <= self.proxy_corr <= 1.0:
            raise ValueError("proxy_corr must lie in [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Cohort:
    X1: np.ndarray
    X2: np.ndarray
    y: np.ndarray
    b: np.ndarray


@dataclass
class SimData:
    config: SimConfig
    cohorts: dict[str, Cohort]
    directions: dict[str, np.ndarray] = field(repr=False)


def _unit(rng: np.random.Generator, d: int) -> np.ndarray:
    v = rng.normal(size=d)
    return v / np.linalg.norm(v)


def _draw_cohort(
    rng: np.random.Generator,
    cfg: SimConfig,
    directions: dict[str, np.ndarray],
    rho: float,
    shift: float,
) -> Cohort:
    n = cfg.n_per_cohort
    y = rng.integers(0, 2, size=n)
    s = 2.0 * y - 1.0
    b = shift + rho * s + np.sqrt(1.0 - rho**2) * rng.normal(size=n)
    X1 = (
        cfg.beta1 * np.outer(s, directions["u1"])
        + cfg.noise * rng.normal(size=(n, cfg.d1))
    )
    batch_seen = b
    if cfg.confounder == "proxy":
        batch_seen = proxy_signal(b, cfg.proxy_corr, rng)
    X2 = (
        cfg.beta2 * np.outer(s, directions["u2"])
        + cfg.alpha * np.outer(batch_seen, directions["v2"])
        + cfg.noise * rng.normal(size=(n, cfg.d2))
    )
    return Cohort(X1=X1, X2=X2, y=y, b=b)


def simulate(cfg: SimConfig) -> SimData:
    """Draw the three cohorts. Same config, same data."""
    rngs = spawn_rngs(cfg.seed, _STREAMS)
    dir_rng = rngs["directions"]
    directions = {
        "u1": _unit(dir_rng, cfg.d1),
        "u2": _unit(dir_rng, cfg.d2),
        "v2": _unit(dir_rng, cfg.d2),
    }
    # Stage-1 draws above are unchanged; the confounder only overrides v2.
    directions["v2"] = batch_direction(
        cfg.confounder, directions["u2"], directions["v2"], rngs["confound"]
    )
    cohorts = {
        "A_prime": _draw_cohort(rngs["A_prime"], cfg, directions, cfg.rho, 0.0),
        "B": _draw_cohort(rngs["B"], cfg, directions, cfg.rho, 0.0),
        "C": _draw_cohort(rngs["C"], cfg, directions, cfg.rho_c, cfg.shift),
    }
    return SimData(config=cfg, cohorts=cohorts, directions=directions)
