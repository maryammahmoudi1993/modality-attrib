"""Confounder injection: how batch reaches modality 2.

Three kinds, each a small pure function. They decide *where* in feature space
the batch effect lands (``v2``) and *how* batch is seen (directly or through a
noisy proxy). These are this project's simplified definitions, chosen for a
linear simulator; they are not copied from any paper.

    direct      batch moves X2 along the outcome direction u2. The batch
                effect is indistinguishable in direction from the biology.
    orthogonal  batch moves X2 along a direction orthogonal to u2. The batch
                shift is invisible to a probe aimed at the outcome direction.
    proxy       batch reaches X2 only through a noisy proxy
                q = gamma * b + sqrt(1 - gamma^2) * eta, with eta independent
                of b. gamma = 1 recovers direct batch dependence.

``random`` keeps the stage-1 behaviour (a random direction) and is the default
so earlier results stay reproducible.
"""

import numpy as np

KINDS = ("random", "direct", "orthogonal", "proxy")


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("cannot normalise a zero vector")
    return v / norm


def direct_direction(u2: np.ndarray) -> np.ndarray:
    """Batch direction equal to the outcome direction."""
    return _unit(np.asarray(u2, dtype=float))


def orthogonal_direction(u2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random unit direction orthogonal to ``u2`` (needs at least 2 dimensions)."""
    u2 = _unit(np.asarray(u2, dtype=float))
    if u2.size < 2:
        raise ValueError("an orthogonal direction needs at least 2 dimensions")
    # Resample if the draw is (almost) parallel to u2: the residual would then
    # be rounding noise and normalising it would not give an orthogonal vector.
    for _ in range(10):
        w = rng.normal(size=u2.size)
        w = w - (w @ u2) * u2
        w = w - (w @ u2) * u2  # second pass removes rounding leftovers
        if np.linalg.norm(w) > 1e-6 * np.sqrt(u2.size):
            return _unit(w)
    raise RuntimeError("could not draw a direction orthogonal to u2")


def proxy_signal(
    b: np.ndarray, proxy_corr: float, rng: np.random.Generator
) -> np.ndarray:
    """Noisy proxy of batch with correlation ``proxy_corr`` to ``b``.

    For unit-variance b the proxy has unit variance and corr(q, b) = proxy_corr.
    A mean shift in b moves the proxy by ``proxy_corr`` times as much.
    """
    if not 0.0 <= proxy_corr <= 1.0:
        raise ValueError("proxy_corr must lie in [0, 1]")
    eta = rng.normal(size=np.shape(b))
    return proxy_corr * b + np.sqrt(1.0 - proxy_corr**2) * eta


def batch_direction(
    kind: str, u2: np.ndarray, v2_random: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Direction in X2 that batch pushes along, for a confounder kind.

    ``v2_random`` is the stage-1 random direction, returned for ``random`` and
    ``proxy`` (the proxy kind differs in *how* batch is seen, not where).
    """
    if kind not in KINDS:
        raise ValueError(f"unknown confounder kind {kind!r}; expected one of {KINDS}")
    if kind == "direct":
        return direct_direction(u2)
    if kind == "orthogonal":
        return orthogonal_direction(u2, rng)
    return _unit(np.asarray(v2_random, dtype=float))
