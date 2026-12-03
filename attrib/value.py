"""Coalition value shared by ablation and Shapley.

The value of a set S of modalities is the AUC of the model when only the
modalities in S carry their real data and every other modality is replaced
by a baseline:

    zero         all-zero input
    mean         the mean of a reference sample (normally the training cohort)
    permutation  rows of the absent modality shuffled across samples, averaged
                 over ``n_perm`` shuffles. Breaks the link to y and to the
                 other modality but keeps the marginal distribution.

The empty set has a value too (both modalities replaced); for a model with no
information that is about 0.5.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

BASELINES = ("zero", "mean", "permutation")


@dataclass
class ValueFn:
    model: object
    X1: np.ndarray
    X2: np.ndarray
    y: np.ndarray
    baseline: str
    ref_means: tuple[np.ndarray, np.ndarray] | None = None
    rng: np.random.Generator | None = None
    n_perm: int = 20
    cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.baseline not in BASELINES:
            raise ValueError(f"baseline must be one of {BASELINES}")
        if self.baseline == "mean" and self.ref_means is None:
            raise ValueError("the mean baseline needs ref_means (X1 mean, X2 mean)")
        if self.baseline == "permutation" and self.rng is None:
            raise ValueError("the permutation baseline needs an rng")
        if len(np.unique(self.y)) < 2:
            raise ValueError("AUC needs both classes in y")

    def _replace(self, X: np.ndarray, which: int) -> np.ndarray:
        if self.baseline == "zero":
            return np.zeros_like(X)
        if self.baseline == "mean":
            return np.broadcast_to(self.ref_means[which], X.shape).copy()
        return X[self.rng.permutation(len(X))]

    def _auc(self, X1: np.ndarray, X2: np.ndarray) -> float:
        return float(roc_auc_score(self.y, self.model.predict_proba(X1, X2)))

    def __call__(self, present: frozenset) -> float:
        """Value of the coalition ``present`` (a subset of {1, 2})."""
        if not present <= {1, 2}:
            raise ValueError("present must be a subset of {1, 2}")
        if present in self.cache:
            return self.cache[present]
        if len(present) == 2:
            value = self._auc(self.X1, self.X2)
        else:
            draws = self.n_perm if self.baseline == "permutation" else 1
            scores = []
            for _ in range(draws):
                X1 = self.X1 if 1 in present else self._replace(self.X1, 0)
                X2 = self.X2 if 2 in present else self._replace(self.X2, 1)
                scores.append(self._auc(X1, X2))
            value = float(np.mean(scores))
        self.cache[present] = value
        return value
