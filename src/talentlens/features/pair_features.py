"""Pair features: numbers that describe how a resume relates to a JD.

Design rules (from the Module 2 findings):
  * Ratios, not raw counts (raw skill counts mostly measure resume length).
  * Experience enters as fit (gap, short, over), never as the JD's raw required years
    (that was confounded with job family - the "required-years paradox").
  * Missing values stay NaN and get explicit *_missing flags; model pipelines decide how to impute.
  * Nothing identifies a specific JD or resume (no ids, no raw words) -> no memorisation.
"""
from __future__ import annotations

import math

import numpy as np

from talentlens.features.ledger import MATCHED, MISMATCH, MISSING_INFO, NOT_FOUND, LedgerItem, candidate_years
from talentlens.features.profiles import JDProfile, ResumeProfile
from talentlens.nlp.semantic import best_matches

FEATURE_GROUPS = {
    "skills": ["n_mand_skills_log", "n_pref_skills_log", "mand_exact_cov", "mand_cov", "pref_cov", "mand_missing_log",
               "mand_sem_mean", "unknown_n_log", "unknown_cov", "skill_jaccard", "no_mand_skills"],
    "experience": ["cand_years", "exp_gap", "exp_short", "exp_over", "exp_meets", "cand_years_missing",
                   "req_years_missing", "stated_dated_diff"],
    "education": ["edu_level", "edu_gap", "edu_meets", "edu_missing", "edu_req_missing"],
    "semantic": ["sim_doc", "sim_profile", "sim_head", "req_cov_mean", "req_cov_p25", "req_cov_max", "tfidf_sim"],
    "context": ["family_match", "n_resume_sections", "n_resume_skills_log"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
# resume_len_log / jd_len_log are still computed (for reports) but NOT model inputs: Module 2 found no length
# signal (rho ~0), yet the first models leaned on length heavily and failed on a short, clean resume (Module 5).
REPORT_ONLY = ["resume_len_log", "jd_len_log"]

# Embedding interaction: element-wise product of the resume and JD profile vectors (MiniLM, 384 dims).
# The model compresses it with PCA inside its pipeline (fitted on training data only).
EMB_DIM = 384
EMB_FEATURES = [f"emb_{i}" for i in range(EMB_DIM)]


def embedding_interaction(r: ResumeProfile, j: JDProfile) -> np.ndarray:
    return (r.profile_vec * j.profile_vec).astype(np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b)


def compute_features(r: ResumeProfile, j: JDProfile, ledger: list[LedgerItem], tfidf=None) -> dict[str, float]:
    f: dict[str, float] = {}
    nan = float("nan")

    # ---- skills (from the ledger) ----
    mand = [i for i in ledger if i.kind == "skill" and i.importance == "mandatory"]
    pref = [i for i in ledger if i.kind == "skill" and i.importance == "preferred"]
    unk = [i for i in ledger if i.kind == "unfamiliar"]
    f["n_mand_skills_log"] = math.log1p(len(mand))
    f["n_pref_skills_log"] = math.log1p(len(pref))
    f["no_mand_skills"] = float(len(mand) == 0)
    f["mand_exact_cov"] = sum(i.method == "exact" for i in mand) / len(mand) if mand else nan
    f["mand_cov"] = sum(i.status == MATCHED for i in mand) / len(mand) if mand else nan
    f["pref_cov"] = sum(i.status == MATCHED for i in pref) / len(pref) if pref else nan
    f["mand_missing_log"] = math.log1p(sum(i.status == NOT_FOUND for i in mand))
    f["mand_sem_mean"] = float(np.mean([i.score if i.score is not None else 0.0 for i in mand])) if mand else nan
    f["unknown_n_log"] = math.log1p(len(unk))
    f["unknown_cov"] = sum(i.status == MATCHED for i in unk) / len(unk) if unk else nan
    rs = {s for s in r.skills}
    js = set(j.req.mandatory_skills) | set(j.req.preferred_skills)
    f["skill_jaccard"] = len(rs & js) / len(rs | js) if (rs | js) else 0.0

    # ---- experience ----
    have, _ = candidate_years(r)
    need = j.req.required_years
    f["cand_years"] = have if have is not None else nan
    f["cand_years_missing"] = float(have is None)
    f["req_years_missing"] = float(need is None)
    if have is not None and need is not None:
        f["exp_gap"] = have - need
        f["exp_short"] = max(0.0, need - have)
        f["exp_over"] = max(0.0, have - need)
        f["exp_meets"] = float(have >= need)
    else:
        f["exp_gap"] = f["exp_short"] = f["exp_over"] = f["exp_meets"] = nan
    f["stated_dated_diff"] = (r.dated_years - r.stated_years) if (r.stated_years is not None and r.dated_years is not None) else nan

    # ---- education ----
    f["edu_level"] = float(r.edu_level) if r.edu_level > 0 else nan
    f["edu_missing"] = float(r.edu_level == 0)
    f["edu_req_missing"] = float(j.req.required_edu == 0)
    if r.edu_level > 0 and j.req.required_edu > 0:
        f["edu_gap"] = float(r.edu_level - j.req.required_edu)
        f["edu_meets"] = float(r.edu_level >= j.req.required_edu)
    else:
        f["edu_gap"] = f["edu_meets"] = nan

    # ---- semantic similarity ----
    f["sim_doc"] = _cos(r.doc_vec, j.doc_vec)
    f["sim_profile"] = _cos(r.profile_vec, j.profile_vec)
    f["sim_head"] = _cos(r.head_vec, j.head_vec)
    sims, _ = best_matches(j.req_emb, r.chunk_emb)
    if len(sims):
        f["req_cov_mean"], f["req_cov_p25"], f["req_cov_max"] = float(sims.mean()), float(np.percentile(sims, 25)), float(sims.max())
    else:
        f["req_cov_mean"] = f["req_cov_p25"] = f["req_cov_max"] = nan
    if tfidf is not None:
        a, b = tfidf.transform([r.text]), tfidf.transform([j.text])
        f["tfidf_sim"] = float(a.multiply(b).sum())
    else:
        f["tfidf_sim"] = nan

    # ---- context / document quality ----
    f["family_match"] = float(r.family == j.family and r.family != "Other")
    f["resume_len_log"] = math.log1p(len(r.text))
    f["jd_len_log"] = math.log1p(len(j.text))
    f["n_resume_sections"] = float(len(r.sections))
    f["n_resume_skills_log"] = math.log1p(len(r.skills))
    return {k: f[k] for k in FEATURES + REPORT_ONLY}


def ledger_summary(ledger: list[LedgerItem]) -> dict[str, int]:
    """Counts used for EDA / reporting (not model features)."""
    out = {}
    for s in (MATCHED, NOT_FOUND, MISSING_INFO, MISMATCH):
        out[f"n_{s.lower()}"] = sum(i.status == s for i in ledger)
    return out
