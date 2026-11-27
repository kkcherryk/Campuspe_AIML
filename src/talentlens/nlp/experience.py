"""Years-of-experience extraction for resumes and job descriptions.

Resume: two independent signals, both reported so later code can tell them apart.
  * stated_years : explicit claims like "7+ years of experience" (max claim).
  * dated_years  : total length of employment date ranges ("Jan 2015 - Present"),
                   with overlapping ranges merged so parallel jobs are not double-counted.
JD: required_years = the most demanding "N+ years" requirement (lower bound of ranges,
    e.g. "3-5 years" -> 3).
Missing evidence returns None, never 0: "not stated" is different from "zero years".
"""
from __future__ import annotations

import re
from datetime import date

CURRENT_YEAR = date.today().year

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty-five": 25, "thirty": 30}
_NUM = r"(?<![A-Za-z\d.])(\d{1,2}(?:\.\d)?|" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")"


def _to_float(s: str) -> float:
    s = s.lower()
    return float(_WORDS[s]) if s in _WORDS else float(s)
_YEARS = r"\s*\+?\s*(?:-|to|–)?\s*(?:\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\b"
# the context window is a lookahead so it does not swallow the next "N years" match
_STATED = re.compile(_NUM + _YEARS + r"(?=(?P<tail>.{0,60}))", re.IGNORECASE | re.DOTALL)
_EXP_WORD = re.compile(r"experien|exp\b|work|professional|industry|background|career", re.IGNORECASE)

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_YEAR = r"((?:19[7-9]\d|20[0-3]\d))"
_END = r"(?:" + _YEAR + r"|(present|current|now|till date|to date|today))"
_RANGE = re.compile(
    r"(?:" + _MONTH + r"\s*|\d{1,2}/)?" + _YEAR + r"\s*(?:-|–|—|to|until)\s*(?:" + _MONTH + r"\s*|\d{1,2}/)?" + _END,
    re.IGNORECASE,
)


def stated_years(text: str) -> float | None:
    vals = []
    for m in _STATED.finditer(text or ""):
        v = _to_float(m.group(1))
        if 0 < v <= 45 and _EXP_WORD.search(m.group("tail")):
            vals.append(v)
    return max(vals) if vals else None


def dated_years(text: str) -> float | None:
    spans = []
    for m in _RANGE.finditer(text or ""):
        start = int(m.group(1))
        end = CURRENT_YEAR if m.group(3) else int(m.group(2))
        if start <= end <= CURRENT_YEAR and end - start <= 45:
            spans.append((start, end))
    if not spans:
        return None
    spans.sort()
    total, (cs, ce) = 0, spans[0]
    for s, e in spans[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            total += ce - cs
            cs, ce = s, e
    total += ce - cs
    return float(total)


def required_years(jd: str) -> float | None:
    vals = []
    for m in _STATED.finditer(jd or ""):
        v = _to_float(m.group(1))
        if 0 < v <= 25 and _EXP_WORD.search(m.group("tail")):
            vals.append(v)
    return max(vals) if vals else None
