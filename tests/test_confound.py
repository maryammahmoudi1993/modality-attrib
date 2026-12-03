import numpy as np
import pytest

from confound.inject import (
    KINDS,
    batch_direction,
    direct_direction,
    orthogonal_direction,
    proxy_signal,
)
from sim.simulator import SimConfig, simulate


def rng(seed=0):
    return np.random.default_rng(seed)


def test_direct_direction_is_u2_normalised():
    u2 = np.array([3.0, 4.0])
    assert np.allclose(direct_direction(u2), [0.6, 0.8])


def test_orthogonal_direction_is_unit_and_orthogonal():
    u2 = rng(1).normal(size=20)
    u2 /= np.linalg.norm(u2)
    for seed in range(5):
        w = orthogonal_direction(u2, rng(seed))
        assert np.linalg.norm(w) == pytest.approx(1.0)
        assert abs(w @ u2) < 1e-10


def test_orthogonal_direction_survives_a_draw_parallel_to_u2():
    # Same seed for u2 and for the random draw makes the first draw equal u2.
    u2 = rng(1).normal(size=20)
    u2 /= np.linalg.norm(u2)
    w = orthogonal_direction(u2, rng(1))
    assert np.linalg.norm(w) == pytest.approx(1.0)
    assert abs(w @ u2) < 1e-10


def test_orthogonal_direction_needs_two_dimensions():
    with pytest.raises(ValueError):
        orthogonal_direction(np.array([1.0]), rng())


def test_zero_vector_rejected():
    with pytest.raises(ValueError):
        direct_direction(np.zeros(3))


def test_proxy_signal_correlation_and_scale():
    b = rng(0).normal(size=200_000)
    q = proxy_signal(b, 0.6, rng(1))
    assert np.corrcoef(q, b)[0, 1] == pytest.approx(0.6, abs=0.01)
    assert q.std() == pytest.approx(1.0, abs=0.01)


def test_proxy_corr_one_is_exact_batch():
    b = rng(0).normal(size=100)
    assert np.allclose(proxy_signal(b, 1.0, rng(1)), b)


def test_proxy_corr_zero_is_independent_of_batch():
    b = rng(0).normal(size=200_000)
    q = proxy_signal(b, 0.0, rng(1))
    assert abs(np.corrcoef(q, b)[0, 1]) < 0.01


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_proxy_corr_out_of_range_rejected(bad):
    with pytest.raises(ValueError):
        proxy_signal(np.zeros(3), bad, rng())


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        batch_direction("nope", np.ones(3), np.ones(3), rng())


def test_random_and_proxy_keep_the_stage1_direction():
    v = np.array([0.0, 1.0, 0.0])
    u = np.array([1.0, 0.0, 0.0])
    for kind in ("random", "proxy"):
        assert np.allclose(batch_direction(kind, u, v, rng()), v)


def make(**kw):
    base = dict(seed=5, n_per_cohort=4000, alpha=1.0, shift=3.0, rho_c=0.0)
    base.update(kw)
    return SimConfig(**base)


def test_simulator_direct_aligns_v2_with_u2():
    d = simulate(make(confounder="direct")).directions
    assert d["v2"] @ d["u2"] == pytest.approx(1.0)


def test_simulator_orthogonal_makes_v2_orthogonal_to_u2():
    d = simulate(make(confounder="orthogonal")).directions
    assert abs(d["v2"] @ d["u2"]) < 1e-10


def test_orthogonal_shift_is_invisible_along_outcome_direction():
    data = simulate(make(confounder="orthogonal"))
    gap = data.cohorts["C"].X2.mean(axis=0) - data.cohorts["B"].X2.mean(axis=0)
    assert abs(gap @ data.directions["u2"]) < 0.15
    assert gap @ data.directions["v2"] == pytest.approx(3.0, abs=0.2)


def test_direct_shift_lands_on_outcome_direction():
    data = simulate(make(confounder="direct"))
    gap = data.cohorts["C"].X2.mean(axis=0) - data.cohorts["B"].X2.mean(axis=0)
    assert gap @ data.directions["u2"] == pytest.approx(3.0, abs=0.2)


def test_proxy_shift_is_scaled_by_proxy_corr():
    data = simulate(make(confounder="proxy", proxy_corr=0.5))
    gap = data.cohorts["C"].X2.mean(axis=0) - data.cohorts["B"].X2.mean(axis=0)
    assert gap @ data.directions["v2"] == pytest.approx(0.5 * 3.0, abs=0.2)


def test_proxy_makes_batch_dependence_noisier_than_direct():
    # Same alpha, same direction family: the proxy leaves less batch signal in X2.
    def batch_corr(kind):
        data = simulate(make(confounder=kind, proxy_corr=0.3, shift=0.0, rho=0.0))
        c = data.cohorts["B"]
        proj = c.X2 @ data.directions["v2"]
        return abs(np.corrcoef(proj, c.b)[0, 1])

    assert batch_corr("proxy") < batch_corr("direct")


def test_alpha_zero_means_no_confounder_effect_for_every_kind():
    for kind in KINDS:
        data = simulate(make(alpha=0.0, confounder=kind))
        gap = data.cohorts["C"].X2.mean(axis=0) - data.cohorts["B"].X2.mean(axis=0)
        assert np.abs(gap).max() < 0.15


def test_confounder_kind_does_not_change_other_cohorts_modality1():
    a = simulate(make(confounder="direct"))
    b = simulate(make(confounder="orthogonal"))
    assert np.array_equal(a.cohorts["A_prime"].X1, b.cohorts["A_prime"].X1)


def test_invalid_confounder_config_rejected():
    with pytest.raises(ValueError):
        SimConfig(seed=1, confounder="nope")
    with pytest.raises(ValueError):
        SimConfig(seed=1, proxy_corr=2.0)
