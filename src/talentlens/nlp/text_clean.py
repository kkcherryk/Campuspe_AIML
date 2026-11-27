"""Resume / JD text preparation: un-glue section headers, find sections, chunk text.

Why this exists: the scraped resumes lost their line breaks, so headings run into the text
("SummaryHighly motivated...", "...SAS ExperienceBusiness Analyst"). Without splitting them
back out we cannot tell the education section from the experience section.
"""
from __future__ import annotations

import re

from talentlens.data.clean import normalize_text

RESUME_HEADERS = {
    "summary": ["professional summary", "career summary", "executive summary", "summary", "profile",
                "professional profile", "career overview", "overview", "objective", "career focus",
                "professional overview", "about me"],
    "skills": ["technical skills", "core competencies", "core qualifications", "key skills", "skill highlights",
               "skills", "highlights", "areas of expertise", "competencies", "technologies"],
    "experience": ["professional experience", "work experience", "employment history", "work history",
                   "experience", "career history", "relevant experience"],
    "education": ["education and training", "education & training", "academic background", "education",
                  "academic qualifications"],
    "certifications": ["certifications", "certificates", "licenses", "licenses and certifications"],
    "projects": ["projects", "academic projects", "key projects"],
    "other": ["accomplishments", "achievements", "awards", "interests", "languages", "additional information",
              "affiliations", "publications", "volunteer experience", "references"],
}
JD_HEADERS = {
    "responsibilities": ["key responsibilities", "responsibilities", "duties", "what you will do", "what you'll do",
                         "the role", "role description", "job description", "job summary", "position summary",
                         "your impact", "day to day"],
    "requirements": ["requirements", "required qualifications", "minimum qualifications", "basic qualifications",
                     "qualifications", "must have", "must haves", "what you bring", "what we're looking for",
                     "what we are looking for", "who you are", "skills and experience", "required skills",
                     "key skills", "experience required"],
    "preferred": ["preferred qualifications", "preferred skills", "nice to have", "nice-to-have", "bonus points",
                  "pluses", "desired skills", "preferred"],
    "boilerplate": ["about us", "about the company", "who we are", "company description", "benefits", "perks",
                    "compensation", "salary", "pay rate", "equal opportunity", "eeo", "why join us",
                    "what we offer", "our culture", "about the team"],
}
# EEO / legal boilerplate sentences: never treated as requirements
_BOILERPLATE_SENT = re.compile(
    r"equal opportunity|without regard to|race, color|sexual orientation|veteran status|disability|"
    r"reasonable accommodation|e-verify|background check|drug test|401\(?k\)?|health insurance|dental|"
    r"paid time off|\bpto\b|benefits package|per hour|/hr\b|\$\d", re.I)


def _header_regex(headers: dict[str, list[str]]) -> tuple[re.Pattern, dict[str, str]]:
    lookup = {h: sec for sec, hs in headers.items() for h in hs}
    alts = sorted(lookup, key=len, reverse=True)
    # A header is followed by ':' or a line break, or is glued directly to the next Capitalised word
    # ("EducationBachelor"). "Experience in Python" (space + lowercase) is prose, not a header.
    # (?-i:...) keeps the capital-letter check case-sensitive under re.I.
    pat = re.compile(
        r"(?:(?<=^)|(?<=\n)|(?<=[A-Za-z.)\]0-9 ]))\s?(" + "|".join(re.escape(a) for a in alts)
        + r")(?:\s*:|[ \t]*\n|(?-i:(?=[A-Z])))",
        re.I | re.M,
    )
    return pat, lookup


_RES_PAT, _RES_LOOKUP = _header_regex(RESUME_HEADERS)
_JD_PAT, _JD_LOOKUP = _header_regex(JD_HEADERS)


def _split_sections(text: str, pat: re.Pattern, lookup: dict[str, str], first: str) -> dict[str, str]:
    """Return {section: text}. Text before the first header goes to `first`."""
    text = normalize_text(text)
    hits = []
    for m in pat.finditer(text):
        h = m.group(1)
        # a real heading is Capitalised in this data ("Education", "SKILLS"); lowercase is ordinary prose
        if h[0].isupper():
            hits.append((m.start(1), m.end(), lookup[h.lower()]))
    out: dict[str, list[str]] = {}
    prev_end, prev_sec = 0, first
    for start, end, sec in hits:
        chunk = text[prev_end:start].strip()
        if chunk:
            out.setdefault(prev_sec, []).append(chunk)
        prev_end, prev_sec = end, sec
    tail = text[prev_end:].strip()
    if tail:
        out.setdefault(prev_sec, []).append(tail)
    return {k: "\n".join(v) for k, v in out.items()}


def resume_sections(text: str) -> dict[str, str]:
    return _split_sections(text, _RES_PAT, _RES_LOOKUP, first="summary")


def jd_sections(text: str) -> dict[str, str]:
    return _split_sections(text, _JD_PAT, _JD_LOOKUP, first="responsibilities")


_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9])|\n+|\s*[•●▪◦■·]\s*|(?<=[a-z])(?=[A-Z][a-z])")


def chunks(text: str, max_words: int = 40) -> list[str]:
    """Split into short units (bullets, sentences, list items) for semantic matching.
    Comma-separated skill lists are split further so each skill becomes its own chunk."""
    out = []
    for piece in _SENT_SPLIT.split(normalize_text(text)):
        piece = piece.strip(" -–—:,;")
        if len(piece) < 3:
            continue
        words = piece.split()
        if "," in piece and len(words) <= 30 and piece.count(",") >= 2:
            out.extend(p.strip() for p in piece.split(",") if len(p.strip()) >= 2)
        elif len(words) > max_words:
            out.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words))
        else:
            out.append(piece)
    return out


def is_boilerplate(sentence: str) -> bool:
    return bool(_BOILERPLATE_SENT.search(sentence))
