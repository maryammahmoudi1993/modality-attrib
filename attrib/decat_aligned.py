"""decat_aligned: decat_lite redone to follow the official DECAT definitions.

NOT the official implementation and NOT independent of it. Written after reading
the official code (github.com/dst53/decat, Apache-2.0) from its definitions;
see docs/decat_comparison.md. Choices that are not taken from the official code
are marked OWN.

Quantities, per modality (X, y for cohorts A', B, C):

- signal gate (OWN): ridge probe fitted on A' scored on B, label-permutation
  p-value of the AUC, p < alpha.
- P_transfer: Spearman correlation on C between the scores of ridge probes
  fitted independently on A' and on B (no C labels). "Above null" means the
  bootstrap lower bound exceeds the 97.5th percentile of a null made by
  refitting both probes on label-shuffled A' and B.
- D_quantile^task: W1 between B and C after projecting on the A' probe and
  mapping scores to quantiles of the A' score distribution. "Within null" means
  below the 97.5th percentile of a null made by shuffling cohort membership of
  the pooled B and C scores.
- A_norm: cross-modal agreement of shared embeddings (matched pairs minus
  mismatched pairs, cosine), computed once per pair of modalities on cohort B
  (OWN choice of cohort), against a null that shuffles the pairing.

Decision order (official): S2 first, then the signal gate, then S1, then S4.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, wasserstein_distance
from sklearn.preprocessing import StandardScaler

from attrib.decat_lite import auc_with_permutation_p

S1, S2, S3, S4, INDET = (
    "S1_shared",
    "S2_spurious",
    "S3_no_signal",
    "S4_modality_specific",
    "indeterminate",
)


class _Ridge:
    """Ridge probe on standardised features, regressing the centred label."""

    def __init__(self, X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
        self.scaler = StandardScaler().fit(X)
        self.X = self.scaler.transform(X)
        d = self.X.shape[1]
        self.inv = np.linalg.inv(self.X.T @ self.X + alpha * np.eye(d))
        self.w = self.inv @ (self.X.T @ (y - y.mean()))

    def score(self, Z: np.ndarray) -> np.ndarray:
        return self.scaler.transform(Z) @ self.w

    def null_weights(self, Y: np.ndarray) -> np.ndarray:
        """Weights for many label vectors at once; Y is (n, P)."""
        Yc = Y - Y.mean(axis=0, keepdims=True)
        return self.inv @ (self.X.T @ Yc)


def _spearman_columns(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra = rankdata(a, axis=0)
    rb = rankdata(b, axis=0)
    ra = ra - ra.mean(axis=0)
    rb = rb - rb.mean(axis=0)
    denom = np.sqrt((ra**2).sum(axis=0) * (rb**2).sum(axis=0)).clip(min=1e-12)
    return (ra * rb).sum(axis=0) / denom


def _quantiles_vs_reference(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ref = np.sort(reference)
    return np.searchsorted(ref, scores, side="right") / len(ref)


def cross_modal_agreement(
    U: np.ndarray, V: np.ndarray, n_perm: int, rng: np.random.Generator
) -> tuple[float, float]:
    """A_norm and the 97.5th percentile of its pairing-shuffle null."""
    n = len(U)
    Uh = U / np.linalg.norm(U, axis=1, keepdims=True).clip(min=1e-12)
    Vh = V / np.linalg.norm(V, axis=1, keepdims=True).clip(min=1e-12)
    S = Uh @ Vh.T
    total = S.sum()

    def stat(diag_sum: np.ndarray | float):
        return diag_sum / n - (total - diag_sum) / (n * (n - 1))

    observed = float(stat(np.trace(S)))
    perms = rng.random((n_perm, n)).argsort(axis=1)
    null = stat(S[np.arange(n)[None, :], perms].sum(axis=1))
    return observed, float(np.percentile(null, 97.5))


def decide(
    signal_present: bool,
    transfer_exceeds: bool,
    dq_within_null: bool,
    anorm_exceeds: bool,
) -> str:
    """Official decision order: S2, then the signal gate, then S1, then S4."""
    if transfer_exceeds and not dq_within_null:
        return S2
    if not signal_present:
        return S3
    if anorm_exceeds and transfer_exceeds and dq_within_null:
        return S1
    if transfer_exceeds and dq_within_null:
        return S4
    return INDET


@dataclass
class AlignedResult:
    label: str
    p_signal: float
    transfer: float
    transfer_ci_lower: float
    transfer_null_upper: float
    dquantile: float
    dquantile_null_upper: float
    anorm: float | None
    anorm_null_upper: float | None


def decat_aligned(
    cohorts: dict[str, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    anorm: tuple[float, float] | None = None,
    n_perm: int = 200,
    n_boot: int = 200,
    alpha: float = 0.05,
) -> AlignedResult:
    """Classify one modality. ``anorm`` is (observed, null upper) from
    ``cross_modal_agreement``; without it S1 cannot be assigned."""
    (Xa, ya), (Xb, yb), (Xc, _) = (cohorts[k] for k in ("A_prime", "B", "C"))
    pa, pb = _Ridge(Xa, ya), _Ridge(Xb, yb)

    # signal gate (OWN)
    _, p_signal = auc_with_permutation_p(yb, pa.score(Xb), n_perm, rng)
    signal_present = p_signal < alpha

    # P_transfer
    sa_c, sb_c = pa.score(Xc), pb.score(Xc)
    transfer = float(_spearman_columns(sa_c[:, None], sb_c[:, None])[0])
    idx = rng.integers(0, len(Xc), size=(len(Xc), n_boot))
    boot = _spearman_columns(sa_c[idx], sb_c[idx])
    ci_lower = float(np.percentile(boot, 2.5))
    Ya = np.column_stack([rng.permutation(ya) for _ in range(n_perm)]).astype(float)
    Yb = np.column_stack([rng.permutation(yb) for _ in range(n_perm)]).astype(float)
    null_a = pa.scaler.transform(Xc) @ pa.null_weights(Ya)
    null_b = pb.scaler.transform(Xc) @ pb.null_weights(Yb)
    transfer_null_upper = float(np.percentile(_spearman_columns(null_a, null_b), 97.5))
    transfer_exceeds = ci_lower > transfer_null_upper

    # D_quantile^task
    s_a, s_b, s_c = pa.score(Xa), pa.score(Xb), pa.score(Xc)
    dq = float(
        wasserstein_distance(
            _quantiles_vs_reference(s_b, s_a), _quantiles_vs_reference(s_c, s_a)
        )
    )
    pool = np.concatenate([s_b, s_c])
    null_dq = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(pool)
        null_dq[i] = wasserstein_distance(
            _quantiles_vs_reference(pool[: len(s_b)], s_a),
            _quantiles_vs_reference(pool[len(s_b) :], s_a),
        )
    dq_null_upper = float(np.percentile(null_dq, 97.5))
    dq_within_null = dq < dq_null_upper

    anorm_exceeds = anorm is not None and anorm[0] > anorm[1]

    return AlignedResult(
        label=decide(signal_present, transfer_exceeds, dq_within_null, anorm_exceeds),
        p_signal=float(p_signal),
        transfer=transfer,
        transfer_ci_lower=ci_lower,
        transfer_null_upper=transfer_null_upper,
        dquantile=dq,
        dquantile_null_upper=dq_null_upper,
        anorm=None if anorm is None else float(anorm[0]),
        anorm_null_upper=None if anorm is None else float(anorm[1]),
    )
