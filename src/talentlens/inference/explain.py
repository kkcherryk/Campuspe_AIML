"""Module 7 - model-faithful explanations.

Local (one prediction):
  * EXACT Shapley values over 6 feature groups (skills, experience, education, semantic, context,
    embedding fit) on the 0-100 score. 6 groups -> 2^6 = 64 coalitions, evaluated in one batch, so no
    sampling approximation is needed. "Absent" groups take the value of a typical TRAINING pair
    (median of each engineered feature, mean embedding interaction).
    Property: the group contributions add up exactly to  score(this pair) - score(typical pair).
  * Single-feature effects: change in score when one feature is set to its typical value
    (used to name the specific drivers inside a group).
Global (whole test set): mean |group Shapley| and grouped permutation importance (models/explain_report.py).

Why not plain SHAP KernelExplainer on all 420 inputs: slow (sampling) and the 384 embedding dimensions
are meaningless individually. Grouping keeps it exact, fast and readable.
"""
from __future__ import annotations

import itertools
import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from talentlens.config import ROOT, path
from talentlens.features.pair_features import EMB_FEATURES, FEATURE_GROUPS, FEATURES

GROUPS = {**FEATURE_GROUPS, "embedding_fit": EMB_FEATURES}
GROUP_LABELS = {"skills": "Skills match", "experience": "Experience fit", "education": "Education fit",
                "semantic": "Semantic relevance", "context": "Field / context", "embedding_fit": "Overall meaning (embeddings)"}
FEATURE_LABELS = {
    "n_mand_skills_log": "number of mandatory skills in JD", "n_pref_skills_log": "number of preferred skills in JD",
    "mand_exact_cov": "mandatory skills found (exact)", "mand_cov": "mandatory skills found (exact + semantic)",
    "pref_cov": "preferred skills found", "mand_missing_log": "mandatory skills missing",
    "mand_sem_mean": "closeness to each mandatory skill", "unknown_n_log": "unfamiliar requirements in JD",
    "unknown_cov": "unfamiliar requirements matched", "skill_jaccard": "overall skill overlap",
    "no_mand_skills": "JD lists no taxonomy skills", "cand_years": "candidate years of experience",
    "exp_gap": "experience gap vs requirement", "exp_short": "years short of requirement",
    "exp_over": "years above requirement", "exp_meets": "meets experience requirement",
    "cand_years_missing": "resume states no years", "req_years_missing": "JD states no years",
    "stated_dated_diff": "stated vs dated experience difference", "edu_level": "education level",
    "edu_gap": "education gap vs requirement", "edu_meets": "meets degree requirement",
    "edu_missing": "resume has no education info", "edu_req_missing": "JD states no degree",
    "sim_doc": "whole-document similarity", "sim_profile": "profile vs role similarity",
    "sim_head": "headline similarity", "req_cov_mean": "requirement coverage (avg)",
    "req_cov_p25": "coverage of weakest requirements", "req_cov_max": "best requirement match",
    "tfidf_sim": "keyword overlap", "family_match": "same job family", "n_resume_sections": "resume sections found",
    "n_resume_skills_log": "skills listed in resume",
}


@lru_cache(maxsize=1)
def baseline_row() -> pd.Series:
    """A 'typical training pair': median engineered features, mean embedding interaction."""
    cache = ROOT / "models" / "explain_baseline.json"
    if cache.exists():
        return pd.Series(json.loads(cache.read_text()))
    feats = pd.read_parquet(path("processed") / "features.parquet")
    emb = pd.read_parquet(path("processed") / "pair_emb.parquet")
    dev = feats["split"].isin(["train", "val"]).to_numpy()
    base = {**feats.loc[dev, FEATURES].median().to_dict(), **emb.loc[dev, EMB_FEATURES].mean().to_dict()}
    base = {k: float(v) for k, v in base.items()}
    cache.write_text(json.dumps(base))
    return pd.Series(base)


def _score(model, X: pd.DataFrame) -> np.ndarray:
    p = model.predict_proba(X)
    return 100 * (p[:, 2] + 0.5 * p[:, 1])


def _coalition_matrix(model, row: pd.DataFrame, groups: list[str]) -> tuple[list, np.ndarray]:
    """All 2^n coalitions as one numpy matrix: column j comes from the pair if its group is 'on', else baseline."""
    cols = model.features
    base = baseline_row()[cols].to_numpy(dtype=float)
    x = row[cols].iloc[0].to_numpy(dtype=float)
    col_group = np.array([next((i for i, g in enumerate(groups) if c in GROUPS[g]), -1) for c in cols])
    coalitions = list(itertools.product([0, 1], repeat=len(groups)))
    M = np.array(coalitions, dtype=bool)                       # (2^n, n)
    on = M[:, col_group] if (col_group >= 0).all() else np.c_[M, np.ones((len(M), 1), bool)][:, col_group]
    return coalitions, np.where(on, x, base)


def group_shapley(model, row: pd.DataFrame, _scores: dict | None = None) -> dict:
    """Exact Shapley values of the 0-100 score over the feature groups (in score points)."""
    groups = [g for g in GROUPS if all(c in model.features for c in GROUPS[g])]
    n = len(groups)
    coalitions, X = _coalition_matrix(model, row, groups)
    scores = _scores["coalitions"] if _scores else _score(model, pd.DataFrame(X, columns=model.features))
    v = dict(zip(coalitions, scores))
    phi = {}
    for i, g in enumerate(groups):
        total = 0.0
        for mask in coalitions:
            if mask[i]:
                continue
            s = sum(mask)
            w = math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
            with_i = tuple(1 if k == i else m for k, m in enumerate(mask))
            total += w * (v[with_i] - v[mask])
        phi[g] = total
    full, empty = v[tuple([1] * n)], v[tuple([0] * n)]
    return {"contributions": {g: round(float(phi[g]), 2) for g in groups},
            "typical_pair_score": round(float(empty), 1), "this_score": round(float(full), 1),
            "check_sum": round(float(sum(phi.values()) - (full - empty)), 6)}


def _feature_candidates(row: pd.DataFrame) -> list[str]:
    base, x = baseline_row(), row.iloc[0]
    return [f for f in FEATURES if not (pd.isna(x[f]) and pd.isna(base[f])) and x[f] != base[f]]


def _variant_matrix(model, row: pd.DataFrame, cands: list[str]) -> np.ndarray:
    cols = model.features
    x = row[cols].iloc[0].to_numpy(dtype=float)
    base = baseline_row()
    V = np.tile(x, (len(cands), 1))
    for k, f in enumerate(cands):
        V[k, cols.index(f)] = base[f]
    return V


def feature_effects(model, row: pd.DataFrame, top: int = 6, _scores: dict | None = None) -> list[dict]:
    """Score change if ONE engineered feature took its typical value (positive = this feature helped)."""
    base = baseline_row()
    x = row.iloc[0]
    cands = _feature_candidates(row)
    if not cands:
        return []
    if _scores:
        full, alt = _scores["full"], _scores["variants"]
    else:
        full = _score(model, row[model.features])[0]
        alt = _score(model, pd.DataFrame(_variant_matrix(model, row, cands), columns=model.features))
    eff = sorted(zip(cands, full - alt), key=lambda t: -abs(t[1]))[:top]
    return [{"feature": f, "label": FEATURE_LABELS.get(f, f), "value": None if pd.isna(x[f]) else round(float(x[f]), 3),
             "typical_value": None if pd.isna(base[f]) else round(float(base[f]), 3), "effect_on_score": round(float(d), 2)}
            for f, d in eff if abs(d) >= 0.1]


def explain(model, row: pd.DataFrame) -> dict:
    """One model call for everything: 2^n coalitions + the pair itself + one row per changed feature."""
    groups = [g for g in GROUPS if all(c in model.features for c in GROUPS[g])]
    _, C = _coalition_matrix(model, row, groups)
    cands = _feature_candidates(row)
    V = _variant_matrix(model, row, cands) if cands else np.zeros((0, len(model.features)))
    x = row[model.features].iloc[0].to_numpy(dtype=float)[None, :]
    s = _score(model, pd.DataFrame(np.vstack([C, x, V]), columns=model.features))
    scores = {"coalitions": s[: len(C)], "full": s[len(C)], "variants": s[len(C) + 1:]}
    gs = group_shapley(model, row, scores)
    fe = feature_effects(model, row, _scores=scores)
    parts = sorted(gs["contributions"].items(), key=lambda t: -abs(t[1]))
    sentences = [f"{GROUP_LABELS[g]} {'raised' if v > 0 else 'lowered'} the score by {abs(v):.1f} points"
                 for g, v in parts if abs(v) >= 0.5]
    return {
        "method": "exact Shapley values over feature groups, relative to a typical training pair",
        "typical_pair_score": gs["typical_pair_score"],
        "group_contributions": gs["contributions"],
        "top_feature_effects": fe,
        "narrative": (f"Compared with a typical pair (score {gs['typical_pair_score']:.0f}): "
                      + ("; ".join(sentences) if sentences else "no group changed the score noticeably") + "."),
        "additivity_check": gs["check_sum"],
    }
