import numpy as np
import pytest

from attrib.decat_aligned import (
    INDET,
    S1,
    S2,
    S3,
    S4,
    _Ridge,
    _spearman_columns,
    cross_modal_agreement,
    decat_aligned,
    decide,
)


def rng(seed=0):
    return np.random.default_rng(seed)


def test_spearman_columns_matches_scipy():
    from scipy.stats import spearmanr

    r = rng(0)
    a, b = r.normal(size=(200, 3)), r.normal(size=(200, 3))
    b[:, 0] += a[:, 0]
    got = _spearman_columns(a, b)
    for j in range(3):
        assert got[j] == pytest.approx(spearmanr(a[:, j], b[:, j])[0])


def test_ridge_null_weights_equal_a_direct_fit_on_permuted_labels():
    r = rng(1)
    X = r.normal(size=(300, 5))
    y = r.integers(0, 2, size=300).astype(float)
    probe = _Ridge(X, y)
    perm = r.permutation(y)
    direct = _Ridge(X, perm).w
    batched = probe.null_weights(perm[:, None])[:, 0]
    assert np.allclose(direct, batched)


def test_cross_modal_agreement_independent_vs_paired():
    r = rng(2)
    U = r.normal(size=(300, 4))
    V_indep = r.normal(size=(300, 4))
    V_paired = U + 0.5 * r.normal(size=(300, 4))
    obs, null_upper = cross_modal_agreement(U, V_indep, 200, rng(3))
    assert obs < null_upper
    obs, null_upper = cross_modal_agreement(U, V_paired, 200, rng(3))
    assert obs > null_upper and obs > 0.5


def cohorts(n=800, seed=0, signal=1.5, c_signal=None, shift_dir=None, shift=0.0, d=5):
    """Signal along e1. C can lose the signal or shift along ``shift_dir``."""
    r = rng(seed)
    e1 = np.eye(d)[0]
    out = {}
    for name in ("A_prime", "B", "C"):
        y = r.integers(0, 2, size=n)
        s = 2.0 * y - 1.0
        strength = signal if (name != "C" or c_signal is None) else c_signal
        X = strength * s[:, None] * e1 + r.normal(size=(n, d))
        if name == "C" and shift_dir is not None:
            X = X + shift * shift_dir
        out[name] = (X, y)
    return out


def test_noise_only_is_no_signal():
    res = decat_aligned(cohorts(signal=0.0), rng(1), n_perm=200)
    assert res.label == S3


def test_stable_signal_with_cross_modal_support_is_s1():
    res = decat_aligned(cohorts(), rng(1), anorm=(0.5, 0.1), n_perm=200)
    assert res.label == S1


def test_stable_signal_without_cross_modal_support_is_s4():
    res = decat_aligned(cohorts(), rng(1), anorm=(0.0, 0.1), n_perm=200)
    assert res.label == S4
    res = decat_aligned(cohorts(), rng(1), anorm=None, n_perm=200)
    assert res.label == S4


def test_shift_along_the_signal_direction_is_s2():
    e1 = np.eye(5)[0]
    res = decat_aligned(cohorts(shift_dir=e1, shift=1.5), rng(1), anorm=(0.5, 0.1), n_perm=200)
    assert res.label == S2


def test_shift_orthogonal_to_the_signal_direction_is_not_s2():
    # The documented blind spot: a shift the outcome probe cannot see.
    e2 = np.eye(5)[1]
    res = decat_aligned(cohorts(shift_dir=e2, shift=3.0), rng(1), anorm=(0.5, 0.1), n_perm=200)
    assert res.label != S2


def test_decision_truth_table():
    # (signal, transfer_exceeds, dq_within_null, anorm_exceeds) -> label
    cases = {
        (True, True, False, True): S2,
        (False, True, False, False): S2,  # S2 wins over the missing signal gate
        (False, False, True, True): S3,
        (False, True, True, True): S3,  # no signal, stable: S3
        (True, True, True, True): S1,
        (True, True, True, False): S4,
        (True, False, True, True): INDET,
        (True, False, False, True): INDET,
    }
    for args, expected in cases.items():
        assert decide(*args) == expected, args


def test_same_seed_same_result():
    a = decat_aligned(cohorts(), rng(5), anorm=(0.5, 0.1), n_perm=100)
    b = decat_aligned(cohorts(), rng(5), anorm=(0.5, 0.1), n_perm=100)
    assert a == b
