"""Pattern emission-type classifier (heuristic, trainable)."""
from __future__ import annotations
import numpy as np
from ..core.constants import EMISSION_TYPES
from ..core.logger import get_logger

log = get_logger("ml.classifier")


class EmissionClassifier:
    """A simple, trainable KNN classifier over pattern features."""

    def __init__(self):
        self._model = None
        self._classes_: list[str] = list(EMISSION_TYPES)

    def fit(self, X: np.ndarray, y: list[str]) -> "EmissionClassifier":
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import LabelEncoder
        self._le = LabelEncoder()
        y_enc = self._le.fit_transform(y)
        self._model = KNeighborsClassifier(n_neighbors=3, weights="distance")
        self._model.fit(X, y_enc)
        log.info(f"Trained emission classifier on {len(y)} samples, "
                  f"{len(self._le.classes_)} classes")
        return self

    def predict(self, X: np.ndarray) -> list[str]:
        if self._model is None:
            raise RuntimeError("Classifier not trained yet")
        y_enc = self._model.predict(X)
        return [str(c) for c in self._le.inverse_transform(y_enc)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Classifier not trained yet")
        return self._model.predict_proba(X)
