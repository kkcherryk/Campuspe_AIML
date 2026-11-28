"""Input checks before prediction.

Two kinds of outcome:
  * ERROR   - the input cannot produce a meaningful prediction (empty, unreadable PDF, far too short,
              no readable language). predict() returns {"status": "error", ...} instead of a score.
  * WARNING - we can still predict, but the user should know the result is less reliable
              (very short text, odd formatting, inputs that look swapped, contradictory experience...).

Thresholds were checked against real data (docs/05_prediction.md):
  * Gibberish: valid primary resumes have >= 74% known words (min); the external "gibberish" examples
    peak at 70%. But badly formatted REAL resumes (ALL CAPS, glued words, spaced-out letters) can score
    low too, so a low ratio only blocks the request when almost nothing is recognisable.
  * Swapped inputs: the external set contains JDs pasted into the resume field and vice versa.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from talentlens.data.clean import normalize_text

MAX_CHARS = 60_000
MIN_RESUME_WORDS, WARN_RESUME_WORDS = 15, 80
MIN_JD_WORDS, WARN_JD_WORDS = 8, 20  # under 20 words: warn that requirements may be incomplete

_SPACED = re.compile(r"\b(?:[A-Za-z] ){3,}[A-Za-z]\b")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.'/-]*")
# Only phrases typical of job ads. Plain nouns like "requirements" or "responsibilities" were removed:
# business analysts and HR staff use them in their own resumes (4.5% false warnings in testing).
_JD_CUES = re.compile(r"we are looking for|we're looking for|we are seeking|\byou will\b|\byou'll\b|about us|"
                      r"about the role|the ideal candidate|\bapply (?:now|today|online)|we offer|"
                      r"join (?:our|the) team|what you'll do|preferred qualifications|minimum qualifications|"
                      r"equal opportunity|candidate will|successful candidate|our client|"
                      # colon headings typical of job ads ("Requirements:", "Location:", "Job Title:")
                      r"(?:responsibilities|requirements|qualifications|benefits|job title|job type|"
                      r"salary|pay rate|duration|employment type)\s*:", re.I)
# Structural resume evidence only (not "I"/"my": recruiters write "I am recruiting for my client")
_RES_CUES = re.compile(r"curriculum vitae|professional summary|career objective|"
                       r"\b(?:19|20)\d{2}\s*(?:-|–|to)\s*(?:present|current|(?:19|20)\d{2})|\bgpa\b|"
                       r"\bexpected in\b|work history|employment history|references available", re.I)


@dataclass
class Check:
    ok: bool = True
    error: dict | None = None
    warnings: list[dict] = field(default_factory=list)
    resume: str = ""
    jd: str = ""

    def warn(self, code: str, message: str) -> None:
        self.warnings.append({"code": code, "message": message})

    def fail(self, code: str, message: str) -> "Check":
        self.ok, self.error = False, {"code": code, "message": message}
        return self


@lru_cache(maxsize=1)
def _vocab() -> set[str]:
    import joblib
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    from talentlens.config import ROOT

    return set(joblib.load(ROOT / "models" / "tfidf.joblib").vocabulary_) | set(ENGLISH_STOP_WORDS)


def known_word_ratio(text: str) -> float:
    toks = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", text)]
    if not toks:
        return 0.0
    v = _vocab()
    return sum(t in v for t in toks) / len(toks)


def fix_spaced_letters(text: str) -> str:
    """'C o m m i t t e d' (a common PDF extraction artefact) -> 'Committed'."""
    return _SPACED.sub(lambda m: m.group(0).replace(" ", ""), text)


_GID = re.compile(r"/?gid\d{4,6}")


def strip_glyph_codes(text: str) -> tuple[str, int]:
    """PDFs whose fonts lack a character map come out as '/gid00038/gid00036...'. Remove them, count them."""
    n = len(_GID.findall(text))
    return (_GID.sub(" ", text), n) if n else (text, 0)


def has_resume_content(text: str) -> bool:
    """Any real resume evidence at all: a known skill, an employment date, an education level or a section."""
    from talentlens.nlp.education import resume_level
    from talentlens.nlp.experience import dated_years, stated_years
    from talentlens.nlp.taxonomy import get_matcher
    from talentlens.nlp.text_clean import resume_sections

    return bool(get_matcher().extract(text) or dated_years(text) is not None or stated_years(text) is not None
                or resume_level(text) > 0 or len(resume_sections(text)) > 1)


def has_job_content(text: str) -> bool:
    from talentlens.nlp.experience import required_years
    from talentlens.nlp.requirements import skill_list_items
    from talentlens.nlp.taxonomy import get_matcher

    m = get_matcher()
    items = skill_list_items(text)
    if items and any(m.lookup(i) for i in items):
        return True
    return bool(m.extract(text) or required_years(text) is not None or len(_JD_CUES.findall(text)) >= 2)


def _doc_type_scores(text: str) -> tuple[int, int]:
    head = text[:4000]
    return len(_JD_CUES.findall(head)), len(_RES_CUES.findall(head))


def validate(resume: object, jd: object) -> Check:
    c = Check()
    if resume is None or not isinstance(resume, str) or not resume.strip():
        return c.fail("EMPTY_RESUME", "The resume is empty.")
    if jd is None or not isinstance(jd, str) or not jd.strip():
        return c.fail("EMPTY_JOB_DESCRIPTION", "The job description is empty.")

    r, j = normalize_text(resume), normalize_text(jd)
    for name, text in (("resume", r), ("job description", j)):
        if len(text) > MAX_CHARS:
            c.warn("TRUNCATED", f"The {name} is longer than {MAX_CHARS:,} characters; only the first part was used.")
    r, j = fix_spaced_letters(r[:MAX_CHARS]), fix_spaced_letters(j[:MAX_CHARS])
    r, n_glyph = strip_glyph_codes(r)
    if n_glyph:
        c.warn("PDF_TEXT_PARTLY_UNREADABLE", f"{n_glyph} pieces of the resume could not be decoded (the PDF's font has no "
                                             "character map). Some content may be missing; consider pasting the text.")

    # count words properly: "sql,ai,python" is 3 words, not 1
    rw, jw = len(_WORD.findall(r)), len(_WORD.findall(j))
    if rw < MIN_RESUME_WORDS:
        return c.fail("RESUME_TOO_SHORT", f"The resume has only {rw} words; at least {MIN_RESUME_WORDS} are needed.")
    from talentlens.nlp.requirements import skill_list_items
    is_list = skill_list_items(j) is not None
    if jw < MIN_JD_WORDS and not (is_list and jw >= 2):
        return c.fail("JOB_DESCRIPTION_TOO_SHORT", f"The job description has only {jw} words; at least {MIN_JD_WORDS} are "
                                                   "needed (or a comma-separated list of skills).")
    if rw < WARN_RESUME_WORDS:
        c.warn("SHORT_RESUME", f"The resume is very short ({rw} words); the prediction relies on little evidence.")
    if is_list:
        c.warn("JD_IS_SKILL_LIST", "You entered a skills list, so only skills are compared (not experience or education).")
    elif jw < WARN_JD_WORDS:
        c.warn("SHORT_JOB_DESCRIPTION", f"The job description is very short ({jw} words); requirements may be incomplete.")

    for name, text, code in (("resume", r, "UNREADABLE_RESUME"), ("job description", j, "UNREADABLE_JOB_DESCRIPTION")):
        letters = sum(ch.isalpha() for ch in text)
        latin = sum(ch.isascii() and ch.isalpha() for ch in text)
        if letters and latin / letters < 0.6:
            return c.fail("UNSUPPORTED_LANGUAGE", f"The {name} does not appear to be in English, which is the only language supported.")
        ratio = known_word_ratio(text)
        content = has_resume_content(text) if name == "resume" else has_job_content(text)
        # Block only when BOTH signals agree there is nothing to work with. A low known-word ratio alone also
        # happens for real resumes with glued words or ALL-CAPS layouts, and those must not be rejected.
        if not content and ratio < 0.85:
            return c.fail(code, f"The {name} contains no recognisable {'resume' if name == 'resume' else 'job'} content "
                                f"(no skills, dates, education or requirements; {ratio:.0%} known words). "
                                "It may be gibberish, unrelated text or badly extracted.")
        if not content and not (is_list and name == "job description"):
            # a skills list whose items aren't in the dictionary still gets checked (matched by meaning), so
            # "nothing was found" would contradict the skills-list note above
            c.warn("NO_STRUCTURED_CONTENT", f"No skills, dates or requirements were found in the {name}.")
        if ratio < 0.70:
            c.warn("UNUSUAL_TEXT", f"Only {ratio:.0%} of words in the {name} are recognised (unusual formatting, "
                                   "glued words or heavy jargon). Extraction may be incomplete.")

    rj, rr = _doc_type_scores(r)
    jj, jr = _doc_type_scores(j)
    if rj >= 3 and rj > rr and jr > jj:
        c.warn("INPUTS_LOOK_SWAPPED", "The resume reads like a job description and the job description reads like "
                                      "a resume. Check that they were entered in the right boxes.")
    elif rj >= 3 and rr <= 1:
        c.warn("RESUME_LOOKS_LIKE_JD", "The resume text reads like a job description.")
    elif jr >= 3 and jj <= 1:
        c.warn("JD_LOOKS_LIKE_RESUME", "The job description text reads like a resume.")

    c.resume, c.jd = r, j
    return c
