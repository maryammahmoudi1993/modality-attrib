import numpy as np
import pytest

from attrib.ablation import ablation
from attrib.shapley import shapley_two
from attrib.value import BASELINES, ValueFn
from models.fusion import FusionMLP
from sim.simulator import SimConfig, simulate


class Stub:
    """Scores from fixed linear weights; no training involved."""

    def __init__(self, w1, w2):
        self.w1, self.w2 = w1, w2

    def predict_proba(self, X1, X2):
        z = X1 @ self.w1 + X2 @ self.w2
        return 1.0 / (1.0 + np.exp(-z))


def data(n=3000, d=4, seed=0, sep=1.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    s = 2.0 * y - 1.0
    X1 = sep * s[:, None] * np.ones(d) / np.sqrt(d) + rng.normal(size=(n, d))
    X2 = sep * s[:, None] * np.ones(d) / np.sqrt(d) + rng.normal(size=(n, d))
    return X1, X2, y


def value_fn(model, X1, X2, y, baseline, seed=1, n_perm=30):
    return ValueFn(
        model=model,
        X1=X1,
        X2=X2,
        y=y,
        baseline=baseline,
        ref_means=(X1.mean(axis=0), X2.mean(axis=0)),
        rng=np.random.default_rng(seed),
        n_perm=n_perm,
    )


@pytest.mark.parametrize("baseline", BASELINES)
def test_shapley_efficiency(baseline):
    X1, X2, y = data()
    model = Stub(np.ones(4), 0.5 * np.ones(4))
    out = shapley_two(value_fn(model, X1, X2, y, baseline))
    assert out["phi_1"] + out["phi_2"] == pytest.approx(out["v_full"] - out["v_empty"])


@pytest.mark.parametrize("baseline", BASELINES)
def test_empty_coalition_is_chance(baseline):
    X1, X2, y = data()
    model = Stub(np.ones(4), np.ones(4))
    out = shapley_two(value_fn(model, X1, X2, y, baseline, n_perm=100))
    assert out["v_empty"] == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("baseline", BASELINES)
def test_null_modality_gets_zero_attribution(baseline):
    X1, X2, y = data()
    model = Stub(np.ones(4), np.zeros(4))  # ignores modality 2
    out = shapley_two(value_fn(model, X1, X2, y, baseline, n_perm=100))
    assert out["phi_2"] == pytest.approx(0.0, abs=0.02)
    assert out["phi_1"] > 0.15


def test_shapley_symmetry_for_identical_modalities():
    X1, _, y = data()
    model = Stub(np.ones(4), np.ones(4))
    out = shapley_two(value_fn(model, X1, X1.copy(), y, "zero"))
    assert out["phi_1"] == pytest.approx(out["phi_2"])


def test_ablation_of_ignored_modality_is_zero_for_deterministic_baselines():
    X1, X2, y = data()
    model = Stub(np.ones(4), np.zeros(4))
    for baseline in ("zero", "mean"):
        out = ablation(value_fn(model, X1, X2, y, baseline))
        assert out["drop_2"] == pytest.approx(0.0)
        assert out["drop_1"] > 0.15


def test_ablation_values_are_consistent_with_shapley_values():
    X1, X2, y = data()
    model = Stub(np.ones(4), 0.5 * np.ones(4))
    vf = value_fn(model, X1, X2, y, "zero")
    ab, sh = ablation(vf), shapley_two(vf)
    assert ab["v_full"] == sh["v_full"]
    assert ab["v_only_1"] == sh["v_1"]
    assert ab["v_only_2"] == sh["v_2"]


def test_permutation_baseline_is_reproducible_for_a_seed():
    X1, X2, y = data()
    model = Stub(np.ones(4), np.ones(4))
    a = shapley_two(value_fn(model, X1, X2, y, "permutation", seed=7))
    b = shapley_two(value_fn(model, X1, X2, y, "permutation", seed=7))
    assert a == b


class Interaction:
    """Score is a product of the two modality scores, so constants matter."""

    def __init__(self, w1, w2):
        self.w1, self.w2 = w1, w2

    def predict_proba(self, X1, X2):
        z = (X1 @ self.w1) * (X2 @ self.w2)
        return 1.0 / (1.0 + np.exp(-z))


def test_zero_and_mean_baselines_agree_for_a_linear_model_even_if_uncentred():
    # AUC only sees the ranking. For a linear score, replacing a modality by
    # any constant shifts every score equally and keeps the ranking.
    X1, X2, y = data()
    model = Stub(np.ones(4), np.ones(4))
    zero = shapley_two(value_fn(model, X1 + 5.0, X2, y, "zero"))
    mean = shapley_two(value_fn(model, X1 + 5.0, X2, y, "mean"))
    assert zero["v_2"] == pytest.approx(mean["v_2"])
    assert zero["v_1"] == pytest.approx(mean["v_1"])


def test_zero_and_mean_baselines_differ_for_a_model_with_interaction():
    X1, X2, y = data()
    model = Interaction(np.ones(4), np.ones(4))
    zero = shapley_two(value_fn(model, X1 + 5.0, X2, y, "zero"))
    mean = shapley_two(value_fn(model, X1 + 5.0, X2, y, "mean"))
    assert zero["v_2"] == pytest.approx(0.5, abs=0.02)  # product with 0 is flat
    assert mean["v_2"] > 0.7  # product with a positive constant keeps X2's ranking


def test_value_fn_input_validation():
    X1, X2, y = data(n=50)
    model = Stub(np.ones(4), np.ones(4))
    with pytest.raises(ValueError):
        ValueFn(model, X1, X2, y, baseline="nope")
    with pytest.raises(ValueError):
        ValueFn(model, X1, X2, y, baseline="mean")
    with pytest.raises(ValueError):
        ValueFn(model, X1, X2, y, baseline="permutation")
    with pytest.raises(ValueError):
        ValueFn(model, X1, X2, np.zeros_like(y), baseline="zero")
    with pytest.raises(ValueError):
        value_fn(model, X1, X2, y, "zero")(frozenset({3}))


def test_fusion_mlp_requires_fit():
    with pytest.raises(RuntimeError):
        FusionMLP().predict_proba(np.zeros((2, 3)), np.zeros((2, 3)))


def test_end_to_end_on_simulator_with_trained_model():
    cfg = SimConfig(seed=11, n_per_cohort=1500, alpha=0.0, rho=0.0)
    sim = simulate(cfg)
    a, b = sim.cohorts["A_prime"], sim.cohorts["B"]
    model = FusionMLP(seed=0).fit(a.X1, a.X2, a.y)
    vf = ValueFn(
        model=model,
        X1=b.X1,
        X2=b.X2,
        y=b.y,
        baseline="mean",
        ref_means=(a.X1.mean(axis=0), a.X2.mean(axis=0)),
    )
    out = shapley_two(vf)
    assert out["v_full"] > 0.7
    assert out["phi_1"] + out["phi_2"] == pytest.approx(out["v_full"] - out["v_empty"])
    # Modality 1 carries the stronger biological signal here.
    assert out["phi_1"] > out["phi_2"]
