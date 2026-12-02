import numpy as np
import pytest

from common.repro import load_config
from sim.simulator import COHORTS, SimConfig, simulate


def make(**kw):
    base = dict(seed=3, n_per_cohort=4000)
    base.update(kw)
    return SimConfig(**base)


def test_shapes_and_cohort_names():
    data = simulate(make(d1=7, d2=5))
    assert tuple(data.cohorts) == COHORTS
    for c in data.cohorts.values():
        assert c.X1.shape == (4000, 7)
        assert c.X2.shape == (4000, 5)
        assert c.y.shape == c.b.shape == (4000,)
        assert set(np.unique(c.y)) <= {0, 1}


def test_same_config_same_data():
    a, b = simulate(make()), simulate(make())
    for name in COHORTS:
        assert np.array_equal(a.cohorts[name].X2, b.cohorts[name].X2)


def test_different_seed_different_data():
    a, b = simulate(make(seed=1)), simulate(make(seed=2))
    assert not np.array_equal(a.cohorts["B"].X1, b.cohorts["B"].X1)


def test_cohort_streams_are_independent_of_other_cohort_settings():
    # Changing C's settings must not change the A' or B draws.
    a = simulate(make(shift=0.0, rho_c=0.8))
    b = simulate(make(shift=5.0, rho_c=0.0))
    for name in ("A_prime", "B"):
        assert np.array_equal(a.cohorts[name].X2, b.cohorts[name].X2)


def test_batch_label_association_matches_rho():
    data = simulate(make(rho=0.8, rho_c=0.2))
    corr = lambda c: np.corrcoef(c.b, 2 * c.y - 1)[0, 1]
    assert corr(data.cohorts["A_prime"]) == pytest.approx(0.8, abs=0.04)
    assert corr(data.cohorts["B"]) == pytest.approx(0.8, abs=0.04)
    assert corr(data.cohorts["C"]) == pytest.approx(0.2, abs=0.04)


def test_batch_mean_shift_only_in_c():
    data = simulate(make(shift=2.0))
    assert data.cohorts["A_prime"].b.mean() == pytest.approx(0.0, abs=0.1)
    assert data.cohorts["C"].b.mean() == pytest.approx(2.0, abs=0.1)


def test_alpha_zero_modality2_ignores_batch_shift():
    # Sanity check: with alpha = 0 the batch shift in C cannot reach X2.
    data = simulate(make(alpha=0.0, shift=3.0, rho_c=0.0))
    gap = data.cohorts["C"].X2.mean(axis=0) - data.cohorts["B"].X2.mean(axis=0)
    assert np.abs(gap).max() < 0.15


def test_alpha_positive_modality2_moves_with_batch_shift():
    data = simulate(make(alpha=1.0, shift=3.0, rho_c=0.0))
    gap = data.cohorts["C"].X2.mean(axis=0) - data.cohorts["B"].X2.mean(axis=0)
    along_v2 = gap @ data.directions["v2"]
    assert along_v2 == pytest.approx(1.0 * 3.0, abs=0.2)


def test_modality1_never_depends_on_batch():
    data = simulate(make(alpha=2.0, shift=3.0))
    gap = data.cohorts["C"].X1.mean(axis=0) - data.cohorts["B"].X1.mean(axis=0)
    assert np.abs(gap).max() < 0.15


@pytest.mark.parametrize(
    "kw", [dict(rho=1.5), dict(rho_c=-2), dict(noise=0), dict(n_per_cohort=1), dict(d1=0)]
)
def test_invalid_config_rejected(kw):
    with pytest.raises(ValueError):
        make(**kw)


def test_yaml_config_builds_simconfig():
    cfg = SimConfig(**load_config("configs/sim.yaml"))
    assert cfg.alpha == 0.0
    simulate(cfg)
