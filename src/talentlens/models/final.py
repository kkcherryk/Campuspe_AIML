"""The saved model object: calibrated classifier + a macro-F1-tuned decision rule.

Why two parts?
  * Calibrated probabilities are honest about how likely each class is. Because half the training
    pairs are Unsuitable, those probabilities lean towards Unsuitable - which is correct as a
    probability, but taking the plain argmax then under-predicts the two smaller classes
    (out-of-fold macro-F1 dropped from 0.435 to ~0.41 after calibration).
  * So the probabilities are kept as they are for the 0-100 score and confidence, and only the LABEL
    uses class weights w: label = argmax(P(class) * w_class). The weights are tuned on out-of-fold
    predictions (never on the test set) to maximise macro-F1.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.metrics import f1_score


class TalentLensModel:
    def __init__(self, estimator, class_weights: np.ndarray, features: list[str]):
        self.estimator = estimator
        self.class_weights = np.asarray(class_weights, dtype=float)
        self.features = list(features)

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X[self.features])

    def decide(self, proba: np.ndarray) -> np.ndarray:
        return (proba * self.class_weights).argmax(axis=1)

    def predict(self, X) -> np.ndarray:
        return self.decide(self.predict_proba(X))


def tune_class_weights(y: np.ndarray, proba: np.ndarray, grid=np.round(np.arange(0.8, 3.01, 0.1), 2)) -> tuple[np.ndarray, float]:
    """Unsuitable weight fixed at 1; search weights for Partial and Suitable on a grid."""
    best_w, best_f1 = np.ones(3), f1_score(y, proba.argmax(1), average="macro")
    for w1, w2 in itertools.product(grid, grid):
        w = np.array([1.0, w1, w2])
        f = f1_score(y, (proba * w).argmax(1), average="macro")
        if f > best_f1 + 1e-9:
            best_w, best_f1 = w, f
    return best_w, float(best_f1)
