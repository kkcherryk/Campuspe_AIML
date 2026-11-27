"""Shared pieces for training/evaluation: data loading, metrics, CV splitter, experiment log."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from talentlens.config import ROOT, load_config, path
from talentlens.features.pair_features import FEATURES

SEED = load_config()["seed"]
CLASSES = load_config()["labels"]["order"]
LOG_PATH = ROOT / "experiments" / "log.csv"


from sklearn.base import BaseEstimator, TransformerMixin


class ClipToTrainRange(BaseEstimator, TransformerMixin):
    """Clip every column to the [1st, 99th] percentile seen in TRAINING data (NaN left alone).

    Why: an input unlike anything in training (e.g. a short, clean resume -> TF-IDF similarity above the
    training maximum) otherwise lands where the model has no data and its output is arbitrary. Fitted
    inside each pipeline, so CV folds only ever see their own training range."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.lo_ = X.quantile(self.lower).to_numpy()
        self.hi_ = X.quantile(self.upper).to_numpy()
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_) if not isinstance(X, pd.DataFrame) else X[self.columns_]
        return X.clip(lower=self.lo_, upper=self.hi_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)


def load_features() -> pd.DataFrame:
    return pd.read_parquet(path("processed") / "features.parquet")


def xy(df: pd.DataFrame, features: list[str] | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    return df[features or FEATURES], df["y"].to_numpy()


def grouped_cv(n_splits: int = 5) -> StratifiedGroupKFold:
    """Folds never share a JD group -> CV scores estimate performance on unseen JDs."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def score_from_proba(proba: np.ndarray) -> np.ndarray:
    """0-100 matching score = expected suitability on the ordinal scale (Unsuitable 0, Partial 0.5, Suitable 1)."""
    return 100 * (proba[:, 2] + 0.5 * proba[:, 1])


def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None = None) -> dict:
    out = {
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        **{f"f1_{c}": v for c, v in zip(CLASSES, f1_score(y, pred, average=None, labels=[0, 1, 2]))},
        **{f"precision_{c}": v for c, v in zip(CLASSES, precision_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0))},
        **{f"recall_{c}": v for c, v in zip(CLASSES, recall_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0))},
    }
    if proba is not None:
        out["log_loss"] = log_loss(y, proba, labels=[0, 1, 2])
        out["roc_auc_ovr"] = roc_auc_score(y, proba, multi_class="ovr", labels=[0, 1, 2])
        out["brier_suitable_vs_rest"] = brier_score_loss((y == 2).astype(int), proba[:, 2])
        out["ece"] = expected_calibration_error(y, proba)
        # ordinal agreement of the 0-100 score with the label
        from scipy.stats import spearmanr
        out["score_spearman"] = spearmanr(score_from_proba(proba), y)[0]
    return {k: round(float(v), 4) for k, v in out.items()}


def log_experiment(experiment: str, model: str, params: dict, results: dict, notes: str = "") -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "experiment", "model", "params", "results", "notes"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), experiment, model, json.dumps(params, default=str),
                    json.dumps(results, default=str), notes])


def save_json(obj, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))
