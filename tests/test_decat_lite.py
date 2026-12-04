import numpy as np
import pytest

from attrib.decat_lite import (
    LABELS,
    auc_with_permutation_p,
    class_conditional_w1,
    decat_lite,
    quantile_w1,
    w1_permutation_p,
)


def rng(seed=0):
    return np.random.default_rng(seed)


def test_quantile_w1_of_identical_samples_is_zero():
    a = rng(0).normal(size=500)
    assert quantile_w1(a, a) == 0.0


def test_quantile_w1_of_a_pure_shift_equals_the_shift():
    a = rng(0).normal(size=2000)
    assert quantile_w1(a, a + 1.5) == pytest.approx(1.5)


def test_quantile_w1_is_symmetric():
    a, b = rng(0).normal(size=300), rng(1).normal(size=300) * 2
    assert quantile_w1(a, b) == pytest.approx(quantile_w1(b, a))


def test_auc_perm_matches_known_auc():
    y = np.array([0, 0, 1, 1])
    auc, _ = auc_with_permutation_p(y, np.array([0.1, 0.2, 0.3, 0.4]), 50, rng())
    assert auc == 1.0
    auc, _ = auc_with_permutation_p(y, np.array([0.4, 0.3, 0.2, 0.1]), 50, rng())
    assert auc == 0.0


def test_auc_perm_p_is_small_for_signal_and_large_for_noise():
    r = rng(1)
    y = r.integers(0, 2, size=400)
    signal = y + r.normal(size=400)
    noise = r.normal(size=400)
    assert auc_with_permutation_p(y, signal, 300, rng(2))[1] < 0.01
    assert auc_with_permutation_p(y, noise, 300, rng(3))[1] > 0.05


def test_auc_perm_p_is_roughly_uniform_under_the_null():
    ps = []
    for s in range(200):
        r = rng(s)
        y = r.integers(0, 2, size=100)
        ps.append(auc_with_permutation_p(y, r.normal(size=100), 100, rng(1000 + s))[1])
    assert np.mean(np.array(ps) < 0.1) == pytest.approx(0.1, abs=0.05)


def test_auc_perm_needs_both_classes():
    with pytest.raises(ValueError):
        auc_with_permutation_p(np.zeros(5, dtype=int), np.arange(5.0), 10, rng())


def test_class_conditional_w1_ignores_a_label_mix_difference():
    r = rng(0)
    ya = np.array([0] * 500 + [1] * 500)
    sa = np.where(ya == 1, 2.0, 0.0) + r.normal(size=1000)
    # Same class-conditional distributions, very different class balance.
    yb = np.array([0] * 900 + [1] * 100)
    sb = np.where(yb == 1, 2.0, 0.0) + r.normal(size=1000)
    assert class_conditional_w1(sa, ya, sb, yb) < 0.3


def test_w1_perm_p_detects_a_shift_and_accepts_no_shift():
    r = rng(0)
    y = np.array([0, 1] * 300)
    base = r.normal(size=600)
    shifted = base + 1.0
    _, p_shift = w1_permutation_p(base, y, shifted, y, 100, rng(1))
    other = r.normal(size=600)
    _, p_same = w1_permutation_p(base, y, other, y, 100, rng(2))
    assert p_shift < 0.02
    assert p_same > 0.05


# --- end-to-end labels on hand-built cohorts ---------------------------------


def cohorts(n=800, seed=0, signal=1.5, c_signal=None, c_shift=0.0, noise_only=False):
    """One-feature-block cohorts. C may lose the signal and/or shift."""
    r = rng(seed)
    out = {}
    for name in ("A_prime", "B", "C"):
        y = r.integers(0, 2, size=n)
        s = 2.0 * y - 1.0
        strength = signal if name != "C" or c_signal is None else c_signal
        if noise_only:
            strength = 0.0
        X = strength * s[:, None] * np.ones(5) / np.sqrt(5) + r.normal(size=(n, 5))
        if name == "C":
            X = X + c_shift
        out[name] = (X, y)
    return out


def test_pure_noise_is_no_signal():
    res = decat_lite(cohorts(noise_only=True), rng(1), n_perm=200)
    assert res.label == "no_signal"


def test_stable_transferring_signal_is_shared():
    res = decat_lite(cohorts(), rng(1), n_perm=200)
    assert res.label == "shared"


def test_signal_that_moves_but_transfers_is_spurious():
    res = decat_lite(cohorts(c_shift=1.5), rng(1), n_perm=200)
    assert res.label == "spurious"


def test_signal_that_vanishes_in_c_is_modality_specific():
    res = decat_lite(cohorts(c_signal=0.0), rng(1), n_perm=200)
    assert res.label == "modality_specific"


def test_labels_are_always_from_the_known_set():
    for kw in (dict(), dict(noise_only=True), dict(c_shift=2.0), dict(c_signal=0.0)):
        assert decat_lite(cohorts(**kw), rng(2), n_perm=100).label in LABELS


def test_same_seed_same_result():
    a = decat_lite(cohorts(), rng(5), n_perm=100)
    b = decat_lite(cohorts(), rng(5), n_perm=100)
    assert a == b


def test_indeterminate_band_is_reachable_and_ordered():
    # Noise only, alpha = 0.5, margin = 1.5: p_signal in [0.5, 0.75) must be
    # "indeterminate", p_signal >= 0.75 "no_signal". Both must occur over seeds.
    seen = {}
    for seed in range(40):
        res = decat_lite(
            cohorts(n=200, seed=seed, noise_only=True),
            rng(seed), n_perm=100, alpha=0.5, margin=1.5,
        )
        if res.p_signal >= 0.75:
            assert res.label == "no_signal"
        elif res.p_signal >= 0.5:
            assert res.label == "indeterminate"
        seen[res.label] = True
    assert "indeterminate" in seen and "no_signal" in seen
