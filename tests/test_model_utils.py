"""Tests for score definition and metric helpers."""
import numpy as np

from talentlens.models.common import expected_calibration_error, metrics, score_from_proba


def test_score_definition():
    p = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.3, 0.5]])
    assert np.allclose(score_from_proba(p), [0, 50, 100, 65])


def test_score_is_monotonic_in_suitable_probability():
    lo = score_from_proba(np.array([[0.5, 0.3, 0.2]]))
    hi = score_from_proba(np.array([[0.4, 0.3, 0.3]]))
    assert hi > lo


def test_perfect_calibration_has_zero_ece():
    y = np.array([0, 1, 2, 2])
    p = np.eye(3)[y]
    assert expected_calibration_error(y, p) == 0


def test_class_weights_fix_majority_bias():
    from talentlens.models.final import tune_class_weights

    rng = np.random.default_rng(0)
    y = rng.choice([0, 1, 2], size=600, p=[0.5, 0.25, 0.25])
    # probabilities that carry signal but always lean towards class 0
    p = np.full((600, 3), 0.2)
    p[np.arange(600), y] += 0.25
    p[:, 0] += 0.3 + rng.uniform(-0.1, 0.1, size=600)  # strong enough that plain argmax picks class 0 too often
    p /= p.sum(1, keepdims=True)
    from sklearn.metrics import f1_score
    base = f1_score(y, p.argmax(1), average="macro")
    w, tuned = tune_class_weights(y, p)
    assert tuned > base and w[0] == 1.0


def test_metrics_keys_and_macro_f1():
    y = np.array([0, 0, 1, 2])
    m = metrics(y, y, np.eye(3)[y] * 0.97 + 0.01)  # rows sum to 1
    assert m["macro_f1"] == 1.0 and "roc_auc_ovr" in m and "ece" in m
