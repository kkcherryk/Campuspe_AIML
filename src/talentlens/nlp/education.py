"""Education level extraction on an ordinal scale.

  0 = not stated   1 = high school   2 = associate / diploma
  3 = bachelor     4 = master / MBA  5 = doctorate

Resume -> the HIGHEST level mentioned.  JD -> the LOWEST degree level mentioned near the
word degree/required (e.g. "Bachelor's required, Master's preferred" -> 3).
Short abbreviations are matched case-sensitively and with dots/"in" context, because
"MA" is also Massachusetts and "MS" is also "MS Office".
"""
from __future__ import annotations

import re

LEVELS = {0: "not stated", 1: "high school", 2: "associate/diploma", 3: "bachelor", 4: "master", 5: "doctorate"}

# start boundary that also accepts glued headers like "EducationBachelor of Science"
_B = r"(?:\b|(?-i:(?<=[a-z])(?=[A-Z])))"
_PATTERNS: list[tuple[int, re.Pattern]] = [
    (5, re.compile(_B + r"(ph\.?\s?d|doctorate|doctoral|doctor of)\b", re.I)),
    (4, re.compile(_B + r"(master'?s?|masters|m\.?b\.?a|m\.?tech|m\.?sc|post\s?graduate|graduate degree)\b", re.I)),
    (4, re.compile(r"(?<![A-Z])(M\.S[.:]|M\.A[.:]|MS in|MS,|MS degree|M\.E[.:]|MCA|MPH|MSW)")),
    (3, re.compile(_B + r"(bachelor'?s?|bachelors|b\.?tech|b\.?sc|undergraduate degree|4[- ]year degree|college degree|university degree)\b", re.I)),
    (3, re.compile(r"(?<![A-Z])(B\.S[.:]|B\.A[.:]|BS in|BS,|BS degree|BA in|BA,|B\.E[.:]|BE in|BBA|BCA|B\.Com|BCom)")),
    (2, re.compile(_B + r"(associate'?s? degree|associate of|diploma|a\.a\.s|aas degree)\b", re.I)),
    (1, re.compile(_B + r"(high school|ged|secondary school|12th|hsc)\b", re.I)),
]
_DEGREE_CTX = re.compile(r"degree|required|require|qualification|education|preferred|equivalent|graduate", re.I)


def levels_found(text: str) -> list[int]:
    return sorted({lvl for lvl, p in _PATTERNS if p.search(text or "")})


def resume_level(text: str) -> int:
    found = levels_found(text)
    return max(found) if found else 0


def jd_required_level(jd: str) -> int:
    found = []
    for lvl, p in _PATTERNS:
        for m in p.finditer(jd or ""):
            window = jd[max(0, m.start() - 80): m.end() + 80]
            if _DEGREE_CTX.search(window):
                found.append(lvl)
    return min(found) if found else 0
