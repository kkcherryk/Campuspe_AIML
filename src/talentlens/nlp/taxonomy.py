"""Skill taxonomy loading and dictionary-based skill extraction.

Matching rules (kept simple so they are easy to explain and test):
  * A canonical name is matched case-insensitively, unless it is 3 characters or fewer
    (SQL, AWS, Go, C, R) or marked `case_sensitive: true` (React, Spark, Swift...).
  * An alias written with any capital letter in skills.yaml is matched case-sensitively
    (ML, QA, REST, Excel); an all-lowercase alias is matched case-insensitively.
  * Boundaries: the match must not be glued to other letters/digits, EXCEPT that an
    Uppercase-starting match may follow a lowercase letter. This recovers skills from
    scraped text where line breaks were lost ("SkillsPython, SQL").
  * Single/two-letter languages (C, R, Go) only count if at least one other
    programming skill is present in the same text - otherwise "Grade C" or "Go-getter"
    would become skills.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import yaml

from talentlens.config import ROOT

TAXONOMY_PATH = ROOT / "data" / "taxonomy" / "skills.yaml"
_CONTEXT_REQUIRED = {"C", "R", "Go"}


@dataclass(frozen=True)
class Skill:
    name: str
    category: str


def _pattern(surface: str, case_sensitive: bool) -> re.Pattern:
    body = re.escape(surface).replace(r"\ ", r"[\s\-]+")
    # (?-i:...) keeps the lowercase->Uppercase check case-sensitive even under IGNORECASE
    before = r"(?:(?<![A-Za-z0-9_])|(?-i:(?<=[a-z])(?=[A-Z])))"
    after = r"(?![A-Za-z0-9_+#])" if len(surface) > 1 else r"(?![A-Za-z0-9_+#\-.'&])"
    return re.compile(before + body + after, 0 if case_sensitive else re.IGNORECASE)


class SkillMatcher:
    def __init__(self, taxonomy: dict):
        self._raw = taxonomy
        self.skills: dict[str, Skill] = {}
        # (needle, pattern, canonical): `needle` is a lowercase substring that must be present
        # before the (much slower) regex is run - a cheap pre-filter that skips ~95% of patterns.
        self._patterns: list[tuple[str, re.Pattern, str]] = []
        for name, spec in taxonomy.items():
            name = str(name)
            self.skills[name] = Skill(name, spec["category"])
            cs = bool(spec.get("case_sensitive")) or len(name) <= 3
            self._patterns.append((name.lower().split()[0], _pattern(name, cs), name))
            for alias in spec.get("aliases") or []:
                alias = str(alias)
                self._patterns.append((alias.lower().split()[0], _pattern(alias, alias != alias.lower()), name))

    def extract(self, text: str) -> dict[str, list[str]]:
        """Return {canonical skill: [surface forms found]}."""
        found: dict[str, list[str]] = {}
        if not text:
            return found
        low = text.lower()
        for needle, pat, name in self._patterns:
            if needle not in low:
                continue
            for m in pat.finditer(text):
                found.setdefault(name, []).append(m.group(0))
        if found.keys() & _CONTEXT_REQUIRED:
            other_prog = any(self.skills[s].category == "programming" and s not in _CONTEXT_REQUIRED for s in found)
            if not other_prog:
                for s in _CONTEXT_REQUIRED:
                    found.pop(s, None)
        return found

    def category(self, skill: str) -> str:
        return self.skills[skill].category

    def lookup(self, item: str, fuzzy_cutoff: int = 86) -> tuple[str, str] | None:
        """Map ONE short item from a skill list ("sql", "ml", "data anyasis") to a canonical skill.

        Exact name/alias match ignoring case first; then a typo-tolerant match (rapidfuzz ratio >= cutoff,
        only for items of 5+ characters so "go" can't fuzzy-match "git"). Returns (canonical, method)."""
        key = " ".join(item.lower().split())
        if not hasattr(self, "_lower_index"):
            self._lower_index = {}
            for name, spec in self._raw.items():
                self._lower_index[str(name).lower()] = str(name)
                for a in spec.get("aliases") or []:
                    self._lower_index.setdefault(str(a).lower(), str(name))
        if key in self._lower_index:
            return self._lower_index[key], "exact"
        if len(key) >= 5:
            from rapidfuzz import fuzz, process

            best = process.extractOne(key, list(self._lower_index), scorer=fuzz.ratio, score_cutoff=fuzzy_cutoff)
            if best:
                return self._lower_index[best[0]], f"fuzzy ({best[1]:.0f}% similar to '{best[0]}')"
        return None


@lru_cache(maxsize=1)
def get_matcher() -> SkillMatcher:
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        return SkillMatcher(yaml.safe_load(f))
