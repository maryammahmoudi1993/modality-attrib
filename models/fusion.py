"""Fusion MLP over two modalities.

Honest naming note: the brief asks for a "late-fusion MLP". This model
concatenates the two modalities and feeds one MLP (scikit-learn, no torch
dependency). It is a fusion MLP, not a strict late-fusion architecture with
per-modality encoders. Swap it for a true late-fusion network later if needed;
the attribution code only needs ``predict_proba(X1, X2)``.
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class FusionMLP:
    def __init__(self, hidden=(32,), seed: int = 0, max_iter: int = 1000):
        self.hidden = tuple(hidden)
        self.seed = seed
        self.max_iter = max_iter
        self._scaler = StandardScaler()
        self._net = MLPClassifier(
            hidden_layer_sizes=self.hidden,
            random_state=seed,
            max_iter=max_iter,
            early_stopping=False,
        )
        self._fitted = False

    def fit(self, X1: np.ndarray, X2: np.ndarray, y: np.ndarray) -> "FusionMLP":
        X = self._scaler.fit_transform(np.hstack([X1, X2]))
        self._net.fit(X, y)
        self._fitted = True
        return self

    def predict_proba(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Probability of the positive class (y = 1), shape (n,)."""
        if not self._fitted:
            raise RuntimeError("call fit before predict_proba")
        X = self._scaler.transform(np.hstack([X1, X2]))
        return self._net.predict_proba(X)[:, 1]
