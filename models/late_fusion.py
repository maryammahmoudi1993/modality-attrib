"""Late-fusion classifier: one encoder per modality, decision-level fusion.

Each modality has its own small MLP that sees only that modality. The fusion
layer is a logistic regression on the two encoder logits. To keep the fusion
layer from learning on over-confident in-sample logits, it is fitted on
out-of-fold logits; the encoders are then refitted on all training data.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class _Encoder:
    def __init__(self, hidden, seed, max_iter):
        self.scaler = StandardScaler()
        self.net = MLPClassifier(
            hidden_layer_sizes=hidden, random_state=seed, max_iter=max_iter
        )

    def fit(self, X, y):
        self.net.fit(self.scaler.fit_transform(X), y)
        return self

    def logit(self, X):
        return _logit(self.net.predict_proba(self.scaler.transform(X))[:, 1])


class LateFusion:
    def __init__(self, hidden=(16,), seed: int = 0, max_iter: int = 500, n_folds: int = 5):
        self.hidden = tuple(hidden)
        self.seed = seed
        self.max_iter = max_iter
        self.n_folds = n_folds
        self._fusion = LogisticRegression(max_iter=1000)
        self._enc: list[_Encoder] = []
        self._fitted = False

    def fit(self, X1: np.ndarray, X2: np.ndarray, y: np.ndarray) -> "LateFusion":
        oof = np.zeros((len(y), 2))
        folds = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        for tr, va in folds.split(X1, y):
            for j, X in enumerate((X1, X2)):
                enc = _Encoder(self.hidden, self.seed, self.max_iter).fit(X[tr], y[tr])
                oof[va, j] = enc.logit(X[va])
        self._fusion.fit(oof, y)
        self._enc = [
            _Encoder(self.hidden, self.seed, self.max_iter).fit(X, y) for X in (X1, X2)
        ]
        self._fitted = True
        return self

    def predict_proba(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit before predict_proba")
        z = np.column_stack([self._enc[0].logit(X1), self._enc[1].logit(X2)])
        return self._fusion.predict_proba(z)[:, 1]
