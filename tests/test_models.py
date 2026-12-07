import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from models.cca import CCAClassifier, CCAShared
from models.factory import MODELS, make_model
from models.late_fusion import LateFusion
from sim.simulator import SimConfig, simulate


@pytest.fixture(scope="module")
def sim():
    return simulate(SimConfig(seed=4, n_per_cohort=800, alpha=0.0, rho=0.0))


def test_factory_builds_every_listed_model_and_rejects_others():
    for name in MODELS:
        make_model(name, 0)
    with pytest.raises(ValueError):
        make_model("nope", 0)


def test_cca_shared_shapes_and_requires_fit(sim):
    A = sim.cohorts["A_prime"]
    with pytest.raises(RuntimeError):
        CCAShared(3).embed(A.X1, A.X2)
    U, V = CCAShared(3).fit(A.X1, A.X2).embed(A.X1, A.X2)
    assert U.shape == V.shape == (800, 3)


def test_cca_finds_shared_structure_beyond_chance(sim):
    A, B = sim.cohorts["A_prime"], sim.cohorts["B"]
    U, V = CCAShared(2).fit(A.X1, A.X2).embed(B.X1, B.X2)
    matched = abs(np.corrcoef(U[:, 0], V[:, 0])[0, 1])
    shuffled = abs(np.corrcoef(U[:, 0], V[np.random.default_rng(0).permutation(len(V)), 0])[0, 1])
    # held-out canonical correlation is modest here (one weak shared label signal)
    # but far above what a broken pairing gives
    assert matched > 0.15
    assert matched > 3 * shuffled


@pytest.mark.parametrize("name", MODELS)
def test_models_learn_the_label_and_are_reproducible(sim, name):
    A, B = sim.cohorts["A_prime"], sim.cohorts["B"]
    p1 = make_model(name, 1).fit(A.X1, A.X2, A.y).predict_proba(B.X1, B.X2)
    p2 = make_model(name, 1).fit(A.X1, A.X2, A.y).predict_proba(B.X1, B.X2)
    assert p1.shape == (800,)
    assert np.all((p1 >= 0) & (p1 <= 1))
    assert np.allclose(p1, p2)
    assert roc_auc_score(B.y, p1) > 0.7


def test_late_fusion_encoders_see_only_their_own_modality(sim):
    A, B = sim.cohorts["A_prime"], sim.cohorts["B"]
    model = LateFusion(seed=0).fit(A.X1, A.X2, A.y)
    base = model.predict_proba(B.X1, B.X2)
    # Replacing modality 2 cannot change what the modality-1 encoder outputs;
    # the combined score changes only through the fusion layer.
    z_same = model._enc[0].logit(B.X1)
    model.predict_proba(B.X1, np.zeros_like(B.X2))
    assert np.allclose(z_same, model._enc[0].logit(B.X1))
    assert not np.allclose(base, model.predict_proba(B.X1, np.zeros_like(B.X2)))


def test_unfitted_models_refuse_to_predict():
    for m in (CCAClassifier(), LateFusion()):
        with pytest.raises(RuntimeError):
            m.predict_proba(np.zeros((2, 3)), np.zeros((2, 3)))
