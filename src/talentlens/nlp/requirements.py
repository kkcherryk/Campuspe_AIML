"""Parse a job description into structured requirements.

Rules (all documented in docs/03_features.md):
  * Text in boilerplate sections (about us, benefits, EEO, pay) and boilerplate sentences is ignored.
  * A sentence is PREFERRED if it sits in a "preferred / nice to have" section or contains a preference
    cue ("a plus", "preferred", "nice to have", "bonus", "ideally"...). Otherwise it is MANDATORY.
    Job ads often don't mark anything, so "unmarked" defaults to mandatory - the conservative choice
    for a screening tool, and stated as an assumption.
  * A skill is preferred only if EVERY mention of it is preferred; one mandatory mention wins.
  * Unfamiliar requirements: phrases after cues like "experience with", "knowledge of", "proficiency in"
    that the taxonomy does not recognise. They are kept as free text and matched semantically later,
    so new skills work without code changes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from talentlens.nlp.education import jd_required_level
from talentlens.nlp.experience import required_years
from talentlens.nlp.taxonomy import get_matcher
from talentlens.nlp.text_clean import chunks, is_boilerplate, jd_sections

_PREFERRED = re.compile(r"\b(a plus|is a plus|are a plus|plus\b(?=[.,;)])|preferred|preferably|nice[- ]to[- ]have|"
                        r"bonus|desired|desirable|ideally|advantage|advantageous|good to have|not required)", re.I)
_CUE = re.compile(r"(?:experience (?:with|in|using)|knowledge of|proficien(?:cy|t) (?:in|with)|familiar(?:ity)? with|"
                  r"expertise (?:in|with)|skilled in|understanding of|hands-on (?:experience )?with|background in|"
                  r"working knowledge of|exposure to|certifi(?:ed|cation) in)\s+([^.;:\n]{3,90})", re.I)
_TITLE = re.compile(r"(?:job title|position title|position|title|role)\s*:\s*([^\n.|]{3,80}?)(?=\s*(?:\n|\||location|duration|$|[A-Z][a-z]+:))", re.I)
_SHORT_SLASH = re.compile(r"\b([A-Za-z]{1,2})/([A-Za-z]{1,2})\b")
_SPLIT = re.compile(r",|\band\b|\bor\b|/|&|\(|\)", re.I)
_GENERIC = {"the", "a", "an", "strong", "excellent", "good", "solid", "proven", "ability", "related", "relevant",
            "various", "other", "similar", "etc", "including", "such", "as", "field", "fields", "tools", "work",
            "working", "environment", "industry", "best", "practices", "concepts", "skills", "experience", "years",
            "year", "knowledge", "understanding", "plus", "preferred", "required", "team", "teams", "using", "use",
            "with", "in", "of", "to", "for", "on", "our", "your", "their", "all", "any", "one", "more", "least"}
_GENERIC_SINGLE = {"word", "dev", "analysis", "design", "development", "requirements", "regulations", "quick",
                   "finance", "relational", "operations", "systems", "software", "data", "business", "technology",
                   "technologies", "management", "applications", "application", "support", "testing", "process",
                   "processes", "programming", "databases", "security", "infrastructure", "cloud", "platforms"}


@dataclass
class JDRequirements:
    mandatory_skills: dict[str, str] = field(default_factory=dict)   # skill -> evidence sentence
    preferred_skills: dict[str, str] = field(default_factory=dict)
    unknown_mandatory: list[str] = field(default_factory=list)       # free-text requirements not in taxonomy
    unknown_preferred: list[str] = field(default_factory=list)
    required_years: float | None = None
    required_edu: int = 0
    title: str = ""
    n_requirement_sentences: int = 0
    requirement_sentences: list[str] = field(default_factory=list)


def _clean_phrase(p: str) -> str | None:
    words = [w for w in re.sub(r"[^\w+#./\- ]", " ", p).split() if w]
    while words and words[0].lower() in _GENERIC:
        words.pop(0)
    while words and words[-1].lower() in _GENERIC:
        words.pop()
    if not words or len(words) > 4:
        return None
    if all(w.lower() in _GENERIC or w.isdigit() for w in words):
        return None
    if any(w.lower() in {"is", "are", "will", "be", "can", "you", "we", "this", "that"} for w in words):
        return None  # a clause, not a skill
    if len(words) == 1:
        w = words[0]
        # single words must look like a named technology/tool: Capitalised, ACRONYM, or containing a digit
        looks_named = w[0].isupper() or any(ch.isdigit() for ch in w) or w.isupper()
        if not looks_named or w.lower().endswith("ing") or w.lower() in _GENERIC_SINGLE:
            return None
    elif words[0].lower().endswith("ing") and words[0][0].islower() and len(words) == 2:
        return None  # "developing applications" style verb phrases
    phrase = " ".join(words)
    return phrase if len(phrase) >= 3 else None


_LIST_SPLIT = re.compile(r"[,;\n|•·]+")
_LIST_LABEL = re.compile(r"^\s*(skills?|requirements?|required skills|must have|key skills|tech stack|stack)\s*[:\-]\s*", re.I)


_ACTION_VERBS = {"collect", "clean", "create", "build", "identify", "present", "develop", "manage", "analyse", "analyze",
                 "design", "maintain", "work", "support", "ensure", "prepare", "lead", "drive", "deliver", "implement",
                 "write", "monitor", "coordinate", "assist", "communicate", "report", "perform", "conduct", "provide",
                 "collaborate", "own", "define", "track", "review", "test", "deploy", "handle", "help", "use", "apply"}
_YEARS = re.compile(r"\d+\s*(?:\+|-|–|to)?\s*\d*\s*(?:\+\s*)?(?:years?|yrs?)\b", re.I)


def _looks_like_job_ad(text: str) -> bool:
    """Signs of a real (if short) job description that a bare skills list never has."""
    lines = [ln.strip(" \t*#_-•") for ln in text.splitlines() if ln.strip(" \t*#_-•")]
    if any(ln.endswith(":") for ln in lines):  # section headings like "Responsibilities:"
        return True
    if _YEARS.search(text):  # "0-2 years", "3+ years of experience"
        return True
    sentences = [ln for ln in lines if ln.endswith(".") and len(ln.split()) >= 3]
    verb_lines = [ln for ln in lines if ln.split()[0].lower().strip(",.") in _ACTION_VERBS and len(ln.split()) >= 2]
    return len(sentences) >= 2 or len(verb_lines) >= 2


def skill_list_items(jd: str) -> list[str] | None:
    """If the whole JD is just a list of skills ("data analysis, machine learning, sql, ai"), return the items.

    Only short texts qualify (<= 40 words, at least 2 items, every item <= 5 words), so real job ads -
    which contain comma lists inside long sentences - never trigger this. (Checked: 0 training JDs do.)
    Short job ads ("Responsibilities: - Collect, clean, and analyse datasets.") are excluded too: splitting
    them at commas would turn duties into fake requirements such as "Collect" and "clean"."""
    text = _LIST_LABEL.sub("", jd.strip())
    if len(text.split()) > 40 or _looks_like_job_ad(text):
        return None
    items = [i.strip(" .-*\t") for i in _LIST_SPLIT.split(text)]
    items = [i for i in items if i]
    if len(items) < 2 or any(len(i.split()) > 5 for i in items):
        return None
    return items


def _parse_skill_list(items: list[str], req: JDRequirements) -> JDRequirements:
    m = get_matcher()
    for it in items:
        preferred = bool(_PREFERRED.search(it))
        clean = _PREFERRED.sub("", it).strip(" ()")
        hit = m.lookup(clean) or next(iter(((s, "exact") for s in m.extract(clean))), None)
        if hit and m.category(hit[0]) != "soft":
            target = req.preferred_skills if preferred else req.mandatory_skills
            target.setdefault(hit[0], f"listed skill: '{it}'" + (f" -> {hit[1]}" if hit[1] != "exact" else ""))
        elif clean:
            (req.unknown_preferred if preferred else req.unknown_mandatory).append(clean)
    req.title = "skills list"
    req.requirement_sentences = items
    req.n_requirement_sentences = len(items)
    return req


def parse_jd(jd: str) -> JDRequirements:
    m = get_matcher()
    req = JDRequirements(required_years=required_years(jd), required_edu=jd_required_level(jd))
    items = skill_list_items(jd)
    if items:
        return _parse_skill_list(items, req)
    secs = jd_sections(jd)
    tm = _TITLE.search(jd)
    if tm:
        req.title = tm.group(1).strip()[:100]
    else:  # fall back to the first short line, which is usually the job title
        first = [c for c in chunks(jd[:600]) if 2 <= len(c.split()) <= 10]
        req.title = first[0] if first else ""
    # pasted from chats/markdown: "*2. Data Analyst*" -> "Data Analyst"
    req.title = re.sub(r"^\s*\d+[.)]\s*", "", req.title.strip(" *_#`")).strip(" *_#`")

    mentions: dict[str, list[tuple[bool, str]]] = {}
    unknown: dict[str, bool] = {}
    for sec_name, text in secs.items():
        if sec_name == "boilerplate":
            continue
        for sent in chunks(text):
            if is_boilerplate(sent):
                continue
            preferred = sec_name == "preferred" or bool(_PREFERRED.search(sent))
            if sec_name in ("requirements", "preferred"):
                req.requirement_sentences.append(sent)
            for skill in m.extract(sent):
                if m.category(skill) == "soft":
                    continue
                mentions.setdefault(skill, []).append((preferred, sent))
            for cm in _CUE.finditer(sent):
                # keep short slash pairs whole ("A/B testing", "I/O", "CI/CD"); split real alternatives
                # ("Hibernate/JPA"). Without this, "A/B testing" produced a bogus "B testing" requirement.
                span = _SHORT_SLASH.sub(lambda m: m.group(1) + "∕" + m.group(2), cm.group(1))
                for part in _SPLIT.split(span):
                    part = part.replace("∕", "/")
                    ph = _clean_phrase(part)
                    if ph and not m.extract(ph):
                        unknown[ph] = unknown.get(ph, True) and preferred

    for skill, ms in mentions.items():
        mand = [s for p, s in ms if not p]
        if mand:
            req.mandatory_skills[skill] = mand[0]
        else:
            req.preferred_skills[skill] = ms[0][1]
    seen = set()
    for ph, pref in unknown.items():
        key = ph.lower()
        if key in seen:
            continue
        seen.add(key)
        (req.unknown_preferred if pref else req.unknown_mandatory).append(ph)
    req.unknown_mandatory = req.unknown_mandatory[:8]
    req.unknown_preferred = req.unknown_preferred[:8]
    req.n_requirement_sentences = len(req.requirement_sentences)
    return req
