"""decat_lite: an independent re-implementation of the DECAT idea.

IMPORTANT: this is NOT the official DECAT method. It is written from the
paper's text as summarised in docs/stage0_feasibility.md (post-hoc, frozen
features, linear probes, permutation tests, a Wasserstein quantile statistic,
and a transfer statistic over cohorts A', B and C). The official code
(github.com/dst53/DECAT) has not been read. Where the exact formulas were not
available, the choices below are this project's own and are marked "OWN".

Per modality, from features and labels of three cohorts:

1. Signal (OWN): probe fitted on A' is scored on B and the probe fitted on B
   on A'. The p-value of each AUC comes from permuting the evaluation labels
   (exact for a fixed probe). p_signal = the larger of the two.
2. Transfer (OWN): the same two probes scored on C, p-values from permuting
   the C labels. p_transfer = the larger of the two.
3. Stability (OWN): class-conditional quantile Wasserstein-1 distance between
   probe scores in a reference cohort and in C (probe from A' -> B vs C; probe
   from B -> A' vs C). p-value by permuting cohort membership within class.
   p_stab = min(1, 2 * smaller p). Small p means the score distribution moved.

Decision (labels follow the paper's vocabulary; the rule is OWN except that,
per the stage-0 notes, "spurious" needs transfer above null AND instability):

    p_signal >= margin*alpha                -> no_signal
    alpha <= p_signal < margin*alpha        -> indeterminate
    otherwise:
        p_transfer >= alpha                 -> modality_specific  (OWN meaning:
                                               signal inside cohorts that does
                                               not carry over to C)
        transfers and p_stab <  alpha       -> spurious
        transfers and p_stab >= alpha       -> shared
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ("shared", "spurious", "no_signal", "modality_specific", "indeterminate")


def quantile_w1(a: np.ndarray, b: np.ndarray, n_q: int = 101) -> float:
    """1-D Wasserstein-1 distance approximated on an equally spaced quantile grid."""
    q = np.linspace(0.0, 1.0, n_q)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def _auc_from_ranks(rank_sum: np.ndarray, n1: int, n0: int) -> np.ndarray:
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def auc_with_permutation_p(
    y: np.ndarray, score: np.ndarray, n_perm: int, rng: np.random.Generator
) -> tuple[float, float]:
    """AUC of ``score`` for ``y`` and a one-sided label-permutation p-value."""
    y = np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("both classes are needed")
    ranks = rankdata(score)
    observed = float(_auc_from_ranks(ranks[y == 1].sum(), n1, n0))
    picks = rng.random((n_perm, len(y))).argsort(axis=1)[:, :n1]
    null = _auc_from_ranks(ranks[picks].sum(axis=1), n1, n0)
    p = (1.0 + float((null >= observed).sum())) / (n_perm + 1.0)
    return observed, p


def class_conditional_w1(
    sa: np.ndarray, ya: np.ndarray, sb: np.ndarray, yb: np.ndarray
) -> float:
    """Mean over classes of the quantile W1 between the two score samples."""
    return float(
        np.mean([quantile_w1(sa[ya == k], sb[yb == k]) for k in (0, 1)])
    )


def w1_permutation_p(
    sa: np.ndarray,
    ya: np.ndarray,
    sb: np.ndarray,
    yb: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Observed class-conditional W1 and a permutation p-value (shift => small p)."""
    observed = class_conditional_w1(sa, ya, sb, yb)
    pools = {k: (sa[ya == k], sb[yb == k]) for k in (0, 1)}
    exceed = 0
    for _ in range(n_perm):
        dists = []
        for k in (0, 1):
            a, b = pools[k]
            pool = np.concatenate([a, b])
            rng.shuffle(pool)
            dists.append(quantile_w1(pool[: len(a)], pool[len(a) :]))
        exceed += float(np.mean(dists)) >= observed
    return observed, (1.0 + exceed) / (n_perm + 1.0)


def _probe(X: np.ndarray, y: np.ndarray):
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ).fit(X, y)


@dataclass
class DecatResult:
    label: str
    p_signal: float
    p_transfer: float
    p_stab: float
    auc_in: float  # mean in-cohort AUC (A'->B and B->A')
    auc_c: float  # mean transfer AUC on C
    w1: float  # mean class-conditional W1 (reference vs C)


def decat_lite(
    cohorts: dict[str, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    n_perm: int = 500,
    alpha: float = 0.05,
    margin: float = 2.0,
) -> DecatResult:
    """Classify one modality. ``cohorts`` maps A_prime, B, C to (X, y)."""
    (Xa, ya), (Xb, yb), (Xc, yc) = (cohorts[k] for k in ("A_prime", "B", "C"))
    probe_a, probe_b = _probe(Xa, ya), _probe(Xb, yb)
    # (probe, own training cohort's partner for the in-cohort check, reference)
    pairs = [(probe_a, (Xb, yb)), (probe_b, (Xa, ya))]

    sig_p, sig_auc, tr_p, tr_auc, st_p, w1s = [], [], [], [], [], []
    for probe, (Xref, yref) in pairs:
        s_ref = probe.decision_function(Xref)
        s_c = probe.decision_function(Xc)
        auc, p = auc_with_permutation_p(yref, s_ref, n_perm, rng)
        sig_auc.append(auc)
        sig_p.append(p)
        auc, p = auc_with_permutation_p(yc, s_c, n_perm, rng)
        tr_auc.append(auc)
        tr_p.append(p)
        w1, p = w1_permutation_p(s_ref, yref, s_c, yc, n_perm, rng)
        w1s.append(w1)
        st_p.append(p)

    p_signal = max(sig_p)
    p_transfer = max(tr_p)
    p_stab = min(1.0, 2.0 * min(st_p))

    if p_signal >= margin * alpha:
        label = "no_signal"
    elif p_signal >= alpha:
        label = "indeterminate"
    elif p_transfer >= alpha:
        label = "modality_specific"
    elif p_stab < alpha:
        label = "spurious"
    else:
        label = "shared"
    return DecatResult(
        label=label,
        p_signal=p_signal,
        p_transfer=p_transfer,
        p_stab=p_stab,
        auc_in=float(np.mean(sig_auc)),
        auc_c=float(np.mean(tr_auc)),
        w1=float(np.mean(w1s)),
    )
