"""CCA baseline.

``CCAShared`` fits canonical correlation analysis between the two modalities
and returns per-modality embeddings in the shared canonical space (used for a
cross-modal agreement statistic). ``CCAClassifier`` turns those embeddings into
a classifier with ``predict_proba(X1, X2)`` so that the attribution code can
treat it like any other model.

CCA is unsupervised: components that are shared between the modalities are
found whether they come from the label or from batch.
"""

import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class CCAShared:
    def __init__(self, n_components: int = 5, max_iter: int = 500):
        self.n_components = n_components
        self._cca = CCA(n_components=n_components, max_iter=max_iter)
        self._fitted = False

    def fit(self, X1: np.ndarray, X2: np.ndarray) -> "CCAShared":
        self._cca.fit(X1, X2)
        self._fitted = True
        return self

    def embed(self, X1: np.ndarray, X2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Canonical variates (n, k) for each modality."""
        if not self._fitted:
            raise RuntimeError("call fit before embed")
        return self._cca.transform(X1, X2)


class CCAClassifier:
    def __init__(self, n_components: int = 5, seed: int = 0):
        self.n_components = n_components
        self.seed = seed
        self._shared = CCAShared(n_components)
        self._scaler = StandardScaler()
        self._clf = LogisticRegression(max_iter=1000, random_state=seed)
        self._fitted = False

    def _features(self, X1, X2):
        U, V = self._shared.embed(X1, X2)
        return np.hstack([U, V])

    def fit(self, X1: np.ndarray, X2: np.ndarray, y: np.ndarray) -> "CCAClassifier":
        self._shared.fit(X1, X2)
        F = self._scaler.fit_transform(self._features(X1, X2))
        self._clf.fit(F, y)
        self._fitted = True
        return self

    def predict_proba(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit before predict_proba")
        F = self._scaler.transform(self._features(X1, X2))
        return self._clf.predict_proba(F)[:, 1]
