"""Parse a resume / JD ONCE into a profile (facts + embeddings). Pair features reuse profiles,
so a resume compared against 20 JDs is parsed and embedded only once."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from talentlens.nlp.education import resume_level
from talentlens.nlp.experience import dated_years, stated_years
from talentlens.nlp.job_family import job_family
from talentlens.nlp.requirements import JDRequirements, parse_jd
from talentlens.nlp.semantic import Embedder, default_embedder, mean_vector
from talentlens.nlp.taxonomy import get_matcher
from talentlens.nlp.text_clean import chunks, is_boilerplate, jd_sections, resume_sections


# contact lines are never quoted as evidence: email, link, or a phone number (10+ digits; "2021 - 2024" has 8)
_CONTACT = re.compile(r"\S@\S|(?:\d[\s().+-]*){10,}|https?:|www\.|(?:linkedin|github)\.com", re.I)


@dataclass
class ResumeProfile:
    text: str
    sections: dict[str, str]
    chunks: list[str]
    chunk_emb: np.ndarray
    skills: dict[str, list[str]]            # canonical -> surface forms
    skill_evidence: dict[str, str]          # canonical -> first chunk mentioning it
    stated_years: float | None
    dated_years: float | None
    edu_level: int
    family: str
    doc_vec: np.ndarray
    profile_vec: np.ndarray                 # summary + skills + experience
    head_vec: np.ndarray                    # first lines (headline / summary)


@dataclass
class JDProfile:
    text: str
    req: JDRequirements
    chunks: list[str]                       # non-boilerplate chunks
    req_chunks: list[str]                   # requirement sentences (or all chunks if no section found)
    req_emb: np.ndarray
    family: str
    doc_vec: np.ndarray
    profile_vec: np.ndarray                 # responsibilities + requirements
    head_vec: np.ndarray
    phrase_emb: dict[str, np.ndarray] = field(default_factory=dict)  # skill / unknown phrase -> vector


def build_resume_profile(text: str, emb: Embedder | None = None) -> ResumeProfile:
    emb = emb or default_embedder()
    m = get_matcher()
    secs = resume_sections(text)
    ch = chunks(text)
    ce = emb.encode(ch)
    skills = m.extract(text)
    evidence = {}
    for s, surfaces in skills.items():
        low = [x.lower() for x in surfaces]
        # whole words only: the alias "BI" must not be "found" inside "Mobile Number"
        pat = re.compile("|".join(rf"(?<![a-z0-9]){re.escape(x)}(?![a-z0-9])" for x in low))
        quotable = [c for c in ch if not _CONTACT.search(c)]
        evidence[s] = next((c for c in quotable if pat.search(c.lower())), "") or \
            next((c for c in quotable if any(x in c.lower() for x in low)), "")  # glued text such as "usingPython"
    prof_text = [c for k in ("summary", "skills", "experience") for c in chunks(secs.get(k, ""))]
    pv = mean_vector(emb.encode(prof_text)) if prof_text else mean_vector(ce)
    hv = mean_vector(ce[:3]) if len(ce) else mean_vector(ce)
    return ResumeProfile(text=text, sections=secs, chunks=ch, chunk_emb=ce, skills=skills, skill_evidence=evidence,
                         stated_years=stated_years(text), dated_years=dated_years(text), edu_level=resume_level(text),
                         family=job_family(text), doc_vec=mean_vector(ce), profile_vec=pv, head_vec=hv)


def build_jd_profile(text: str, emb: Embedder | None = None) -> JDProfile:
    emb = emb or default_embedder()
    req = parse_jd(text)
    secs = jd_sections(text)
    useful = [c for k, v in secs.items() if k != "boilerplate" for c in chunks(v) if not is_boilerplate(c)]
    req_chunks = req.requirement_sentences or useful
    req_chunks = [c for c in req_chunks if len(c.split()) >= 3] or useful
    all_emb = emb.encode(useful)
    prof = [c for k in ("responsibilities", "requirements", "preferred") for c in chunks(secs.get(k, "")) if not is_boilerplate(c)]
    phrases = list(req.mandatory_skills) + list(req.preferred_skills) + req.unknown_mandatory + req.unknown_preferred
    pe = emb.encode(phrases)
    return JDProfile(text=text, req=req, chunks=useful, req_chunks=req_chunks, req_emb=emb.encode(req_chunks),
                     family=job_family(text), doc_vec=mean_vector(all_emb),
                     profile_vec=mean_vector(emb.encode(prof)) if prof else mean_vector(all_emb),
                     head_vec=mean_vector(all_emb[:3]), phrase_emb=dict(zip(phrases, pe)))
