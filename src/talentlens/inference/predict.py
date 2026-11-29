"""TalentLens prediction engine.

    from talentlens.inference.predict import predict
    result = predict(resume_text, job_description_text)        # or predict(pdf_bytes, jd)

Returns a JSON-serialisable dict (see docs/05_prediction.md for the full schema):
  status, matching_score (0-100), suitability, probabilities, confidence (conformal set),
  matched_skills, missing_mandatory_requirements, missing_preferred_skills,
  experience_assessment, qualification_assessment, contextual_relevance,
  missing_information vs confirmed_mismatches, explanation, warnings, meta.

What decides what (kept strictly separate):
  * suitability + matching_score + probabilities -> the trained, calibrated ML model (v2 SVM)
  * matched / missing / mismatch lists           -> the deterministic evidence ledger
  * contextual relevance numbers                  -> MiniLM / TF-IDF similarities (also model inputs)
The ledger never overrides the model; when they seem to disagree the explanation says so.
"""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from talentlens.config import ROOT
from talentlens.features.ledger import MATCHED, MISMATCH, MISSING_INFO, NOT_FOUND, build_ledger, candidate_years
from talentlens.features.pair_features import EMB_FEATURES, FEATURES, compute_features, embedding_interaction
from talentlens.features.profiles import build_jd_profile, build_resume_profile
from talentlens.inference.explain import explain
from talentlens.inference.validate import validate
from talentlens.models.common import CLASSES
from talentlens.nlp.education import LEVELS
from talentlens.nlp.file_reader import error_code, file_to_text
from talentlens.nlp.pdf_reader import PDFReadError

SCHEMA_VERSION = "1.0"


@lru_cache(maxsize=1)
def _artifacts() -> dict:
    card = json.loads((ROOT / "models" / "model_card.json").read_text())
    conf = json.loads((ROOT / "models" / "conformal.json").read_text())
    return {"model": joblib.load(ROOT / "models" / "final_model.joblib"),
            "tfidf": joblib.load(ROOT / "models" / "tfidf.joblib"),
            "card": card, "conformal": conf}


def warm_up() -> None:
    """Load the model and the embedding network once (the first call otherwise takes ~15-20 s)."""
    from talentlens.nlp.semantic import default_embedder
    _artifacts()
    default_embedder().encode(["warm up"])


def _num(x):
    if x is None:
        return None
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else round(float(x), 3)
    return x


# ------------------------------------------------------------------ interpretation helpers
def _band(score: float, conf: dict) -> dict:
    for b in conf["score_bands"]:
        lo, hi = (float(v) for v in b["range"].split("-"))
        if lo <= score < hi or (hi >= 100 and score >= lo):
            meaning = {"0-35": "low fit", "35-50": "borderline fit", "50-65": "moderate fit", "65-100": "strong fit signal"}[b["range"]]
            return {"range": b["range"], "meaning": meaning,
                    "observed_label_mix_on_unseen_jds": b["label_mix"]}
    return {}


def _confidence(proba: np.ndarray, conf: dict) -> dict:
    q = conf["q_hat"]
    pset = [CLASSES[i] for i in range(3) if 1 - proba[i] <= q]
    if len(pset) == 1:
        level, note = "high", f"Only '{pset[0]}' is plausible at {conf['target_coverage']:.0%} coverage."
    elif len(pset) == 2:
        level, note = "medium", f"The model cannot separate '{pset[0]}' from '{pset[1]}' with {conf['target_coverage']:.0%} confidence."
    else:
        level, note = "low", "All three labels remain plausible; treat this prediction as weak evidence."
    return {"level": level, "top_probability": round(float(proba.max()), 3), "prediction_set": pset,
            "set_coverage_target": conf["target_coverage"], "note": note,
            "method": "split-conformal prediction on out-of-fold probabilities (unseen job descriptions)"}


def _experience(r, j, ledger) -> dict:
    have, source = candidate_years(r)
    item = next((i for i in ledger if i.kind == "experience"), None)
    out = {"required_years": j.req.required_years, "candidate_years": have, "source": source or None,
           "status": item.status if item else "NO_REQUIREMENT_STATED"}
    if item is None:
        out["detail"] = "The job description does not state a years-of-experience requirement."
    else:
        out["detail"] = item.evidence
    if r.stated_years is not None and r.dated_years is not None and abs(r.stated_years - r.dated_years) >= 5:
        out["note"] = (f"The resume states {r.stated_years:g} years but its employment dates span {r.dated_years:g} years; "
                       "the stated figure was used.")
    return out


def _qualification(r, j, ledger) -> dict:
    item = next((i for i in ledger if i.kind == "education"), None)
    return {"required_level": LEVELS[j.req.required_edu] if j.req.required_edu else None,
            "candidate_level": LEVELS[r.edu_level] if r.edu_level else None,
            "status": item.status if item else "NO_REQUIREMENT_STATED",
            "detail": item.evidence if item else "The job description does not state a degree requirement."}


def _explanation(label: str, score: float, proba: np.ndarray, f: dict, ledger, confidence: dict) -> dict:
    """Plain-language summary built only from the model output and extracted evidence.
    (Module 7 adds model-based feature attributions on top of this.)"""
    mand = [i for i in ledger if i.importance == "mandatory" and i.kind in ("skill", "unfamiliar")]
    got = [i for i in mand if i.status == MATCHED]
    reasons_for, reasons_against = [], []
    if mand:
        share = len(got) / len(mand)
        (reasons_for if share >= 0.5 else reasons_against).append(
            f"{len(got)} of {len(mand)} mandatory skill requirements are evidenced in the resume")
    exp = next((i for i in ledger if i.kind == "experience"), None)
    if exp is not None:
        {MATCHED: reasons_for, MISMATCH: reasons_against}.get(exp.status, reasons_against).append(
            f"experience: {exp.requirement} -> {exp.evidence}")
    edu = next((i for i in ledger if i.kind == "education"), None)
    if edu is not None and edu.status != MATCHED:
        reasons_against.append(f"education: {edu.requirement} -> {edu.evidence}")
    if f.get("family_match") == 1.0:
        reasons_for.append("the resume and the job are in the same job family")
    else:
        reasons_against.append("the resume and the job appear to be in different job families")
    sim = f.get("sim_profile")
    if sim is not None and not math.isnan(sim):
        (reasons_for if sim >= 0.65 else reasons_against).append(
            f"overall semantic similarity of profile and job is {'high' if sim >= 0.70 else 'moderate' if sim >= 0.60 else 'low'} ({sim:.2f})")
    summary = (f"Predicted {label} with a matching score of {score:.0f}/100 "  # model attribution added in predict()
               f"(P(Suitable)={proba[2]:.2f}, P(Partial)={proba[1]:.2f}, P(Unsuitable)={proba[0]:.2f}). "
               f"Confidence: {confidence['level']} - {confidence['note']}")
    return {"summary": summary, "supporting_evidence": reasons_for, "opposing_evidence": reasons_against,
            "note": "The label and score come from the trained model, which weighs all features together; the lists "
                    "above are the extracted evidence it was given, not a rule that produced the label."}


# ------------------------------------------------------------------ main entry point
def predict(resume, job_description: str) -> dict:
    """resume: plain text (str) or file content (bytes: PDF, DOCX, ODT or RTF). job_description: plain text."""
    t0 = time.perf_counter()
    if isinstance(resume, (bytes, bytearray)):
        try:
            resume = file_to_text(bytes(resume))
        except PDFReadError as e:
            return {"status": "error", "error": {"code": error_code(e), "message": str(e)}, "schema_version": SCHEMA_VERSION}

    check = validate(resume, job_description)
    if not check.ok:
        return {"status": "error", "error": check.error, "warnings": check.warnings, "schema_version": SCHEMA_VERSION}

    a = _artifacts()
    r = build_resume_profile(check.resume)
    j = build_jd_profile(check.jd)
    ledger = build_ledger(r, j)
    feats = compute_features(r, j, ledger, a["tfidf"])
    row = pd.DataFrame([{**feats, **dict(zip(EMB_FEATURES, embedding_interaction(r, j)))}])
    proba = a["model"].predict_proba(row)[0]
    label = CLASSES[int(a["model"].decide(proba[None, :])[0])]
    score = float(100 * (proba[2] + 0.5 * proba[1]))
    confidence = _confidence(proba, a["conformal"])
    model_expl = explain(a["model"], row)

    def item(i):
        d = {"requirement": i.requirement, "type": i.kind, "importance": i.importance, "status": i.status,
             "match_method": i.method, "evidence_in_resume": i.evidence or None}
        if i.score is not None and i.method == "semantic":
            d["similarity"] = i.score
        if i.jd_evidence:
            d["job_description_context"] = i.jd_evidence
        return d

    matched = [item(i) for i in ledger if i.status == MATCHED and i.kind in ("skill", "unfamiliar")]
    missing_mand = [item(i) for i in ledger if i.importance == "mandatory" and i.status != MATCHED]
    missing_pref = [item(i) for i in ledger if i.importance == "preferred" and i.status != MATCHED]
    warnings = list(check.warnings)
    if not j.req.mandatory_skills and not j.req.unknown_mandatory:
        warnings.append({"code": "NO_SKILLS_IN_JD", "message": "No specific skills were found in the job description; "
                                                                "the prediction relies on overall similarity."})
    if r.stated_years is not None and r.dated_years is not None and abs(r.stated_years - r.dated_years) >= 5:
        warnings.append({"code": "CONTRADICTORY_EXPERIENCE", "message": "Stated years of experience and employment dates disagree by 5+ years."})

    return {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "matching_score": round(score, 1),
        "suitability": label,
        "score_band": _band(score, a["conformal"]),
        "probabilities": {c: round(float(p), 3) for c, p in zip(CLASSES, proba)},
        "confidence": confidence,
        "matched_skills": matched,
        "missing_mandatory_requirements": missing_mand,
        "missing_preferred_skills": missing_pref,
        "experience_assessment": _experience(r, j, ledger),
        "qualification_assessment": _qualification(r, j, ledger),
        "contextual_relevance": {
            "semantic_similarity_profile": _num(feats["sim_profile"]),
            "semantic_similarity_document": _num(feats["sim_doc"]),
            "requirement_coverage_mean": _num(feats["req_cov_mean"]),
            "keyword_similarity_tfidf": _num(feats["tfidf_sim"]),
            "same_job_family": bool(feats["family_match"]),
            "resume_job_family": r.family, "job_family": j.family,
        },
        "missing_information": [item(i) for i in ledger if i.status == MISSING_INFO],
        "confirmed_mismatches": [item(i) for i in ledger if i.status == MISMATCH],
        "not_evidenced_skills": [item(i) for i in ledger if i.status == NOT_FOUND],
        "explanation": {**_explanation(label, score, proba, feats, ledger, confidence),
                        "model_attribution": model_expl},
        "warnings": warnings,
        "meta": {"model": a["card"].get("model"), "model_version": a["card"].get("version", "v1"),
                 "job_title_guess": j.req.title or None, "resume_words": len(check.resume.split()),
                 "jd_words": len(check.jd.split()), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)},
        "features": {k: _num(v) for k, v in feats.items()},
    }
