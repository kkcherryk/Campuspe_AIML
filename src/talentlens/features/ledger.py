"""Evidence ledger: check every JD requirement against the resume, one by one.

Statuses (this is how we separate missing information from confirmed mismatches):
  MATCHED             the resume shows the requirement is met (with the resume text as evidence)
  NOT_FOUND           a skill the JD asks for is not shown anywhere in the resume. Resumes list what a
                      person HAS, so this means "not demonstrated" - it is reported as a missing
                      requirement, but never called a confirmed mismatch.
  MISSING_INFO        the JD sets a measurable requirement (years, degree) and the resume is silent on it,
                      so it cannot be judged either way
  CONFIRMED_MISMATCH  the resume states something that contradicts the requirement
                      (says 2 years when 5 are required; highest degree is below the one required)

The ledger is deterministic and fully traceable. It produces evidence and features for the ML model;
it does NOT decide the suitability label - the trained model does.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from talentlens.features.profiles import JDProfile, ResumeProfile
from talentlens.nlp.education import LEVELS
from talentlens.nlp.semantic import best_matches, skill_threshold

MATCHED, NOT_FOUND, MISSING_INFO, MISMATCH = "MATCHED", "NOT_FOUND", "MISSING_INFO", "CONFIRMED_MISMATCH"


@dataclass
class LedgerItem:
    requirement: str
    kind: str            # skill | unfamiliar | experience | education
    importance: str      # mandatory | preferred
    status: str
    method: str          # exact | semantic | rule | none
    evidence: str        # resume snippet (or explanation for experience/education)
    jd_evidence: str     # the JD sentence the requirement came from
    score: float | None = None   # cosine for semantic checks

    def to_dict(self) -> dict:
        return asdict(self)


def _evidence_mask(chunks: list[str]) -> np.ndarray:
    """Chunks allowed as semantic evidence. A lone lowercase word left over from splitting a skill
    list ("analysis", "design") is too generic - it matched 'Business Analysis' at 0.72 in testing.
    Single words are kept only if they look like a named tool (Tableau, SAP, S4)."""
    keep = []
    for c in chunks:
        w = c.split()
        keep.append(len(w) >= 2 or (len(w) == 1 and (w[0][:1].isupper() or any(ch.isdigit() for ch in w[0]))))
    return np.array(keep, dtype=bool)


def _skill_items(r: ResumeProfile, j: JDProfile, thr: float) -> list[LedgerItem]:
    items = []
    mask = _evidence_mask(r.chunks)
    cand_emb = r.chunk_emb[mask] if len(r.chunk_emb) else r.chunk_emb
    cand_txt = [c for c, k in zip(r.chunks, mask) if k]
    groups = [(j.req.mandatory_skills, "mandatory", "skill"), (j.req.preferred_skills, "preferred", "skill"),
              ({p: "" for p in j.req.unknown_mandatory}, "mandatory", "unfamiliar"),
              ({p: "" for p in j.req.unknown_preferred}, "preferred", "unfamiliar")]
    for reqs, importance, kind in groups:
        for name, jd_sent in reqs.items():
            if kind == "skill" and name in r.skills:
                items.append(LedgerItem(name, kind, importance, MATCHED, "exact", r.skill_evidence.get(name, "")[:200], jd_sent[:200], 1.0))
                continue
            if kind == "unfamiliar":
                # A new/rare tool name has no meaningful embedding, so check the literal phrase first.
                # (Module 9 found "Zephyrix" written verbatim in the resume reported as NOT_FOUND.)
                lit = re.compile(r"(?<![\w+#])" + re.escape(name) + r"(?![\w+#])", re.I)
                hit = next((c for c in r.chunks if lit.search(c)), None)
                if hit is not None:
                    items.append(LedgerItem(name, kind, importance, MATCHED, "exact", hit[:200], jd_sent[:200], 1.0))
                    continue
            vec = j.phrase_emb.get(name)
            if vec is None or len(cand_emb) == 0:
                items.append(LedgerItem(name, kind, importance, NOT_FOUND, "none", "", jd_sent[:200]))
                continue
            sim, idx = best_matches(vec[None, :], cand_emb)
            sim, idx = float(sim[0]), int(idx[0])
            status = MATCHED if sim >= thr else NOT_FOUND
            items.append(LedgerItem(name, kind, importance, status, "semantic", cand_txt[idx][:200], jd_sent[:200], round(sim, 3)))
    return items


def candidate_years(r: ResumeProfile) -> tuple[float | None, str]:
    """The candidate's own explicit claim is preferred; otherwise the span of dated jobs."""
    if r.stated_years is not None:
        return r.stated_years, "stated in resume"
    if r.dated_years is not None:
        return r.dated_years, "computed from employment dates"
    return None, ""


def _experience_item(r: ResumeProfile, j: JDProfile) -> LedgerItem | None:
    need = j.req.required_years
    if need is None:
        return None
    req_txt = f"{need:g}+ years of experience"
    have, source = candidate_years(r)
    if have is None:
        return LedgerItem(req_txt, "experience", "mandatory", MISSING_INFO, "rule",
                          "No years of experience or dated employment found in the resume.", "")
    if have >= need:
        return LedgerItem(req_txt, "experience", "mandatory", MATCHED, "rule", f"{have:g} years ({source})", "")
    return LedgerItem(req_txt, "experience", "mandatory", MISMATCH, "rule",
                      f"{have:g} years ({source}), {need - have:g} short of the requirement", "")


def _education_item(r: ResumeProfile, j: JDProfile) -> LedgerItem | None:
    need = j.req.required_edu
    if need == 0:
        return None
    req_txt = f"{LEVELS[need]} degree or higher"
    if r.edu_level == 0:
        return LedgerItem(req_txt, "education", "mandatory", MISSING_INFO, "rule", "No education details found in the resume.", "")
    if r.edu_level >= need:
        return LedgerItem(req_txt, "education", "mandatory", MATCHED, "rule", f"highest level found: {LEVELS[r.edu_level]}", "")
    return LedgerItem(req_txt, "education", "mandatory", MISMATCH, "rule", f"highest level found: {LEVELS[r.edu_level]}", "")


def build_ledger(r: ResumeProfile, j: JDProfile, thr: float | None = None) -> list[LedgerItem]:
    thr = skill_threshold() if thr is None else thr
    items = _skill_items(r, j, thr)
    for extra in (_experience_item(r, j), _education_item(r, j)):
        if extra is not None:
            items.append(extra)
    return items
