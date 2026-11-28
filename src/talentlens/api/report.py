"""Downloadable PDF report of one prediction (built with PyMuPDF; no extra dependency).

The report only re-states predict() output: score, label, confidence, requirement checks,
skills and the model's own explanation. Nothing is added or reinterpreted.
"""
from __future__ import annotations

import re
import time

import fitz  # PyMuPDF

LIME = (0.83, 0.96, 0.26)
INK = (0.05, 0.06, 0.05)
GREY = (0.42, 0.44, 0.40)
STATUS_COLOR = {"MATCHED": (0.13, 0.6, 0.3), "NOT_FOUND": (0.8, 0.2, 0.2),
                "MISSING_INFO": (0.2, 0.4, 0.8), "CONFIRMED_MISMATCH": (0.85, 0.5, 0.05)}


def candidate_name(resume: str, fallback: str = "Candidate") -> str:
    """First line of the resume if it looks like a name (1-4 capitalised words), else the fallback."""
    for line in (resume or "").splitlines():
        line = line.strip()
        if not line:
            continue
        words = line.split()
        if 1 <= len(words) <= 4 and all(re.fullmatch(r"[A-Z][a-zA-Z.'-]*", w) for w in words):
            return line
        break
    return fallback


class _Writer:
    def __init__(self):
        self.doc = fitz.open()
        self.page = self.doc.new_page()
        self.y = 50

    def _room(self, h: float) -> None:
        if self.y + h > 800:
            self.page = self.doc.new_page()
            self.y = 50

    def text(self, s: str, size: float = 10, color=INK, bold: bool = False, indent: float = 0, gap: float = 4) -> None:
        font = "hebo" if bold else "helv"
        width = 515 - indent
        # wrap manually so long evidence lines never run off the page
        words, line, lines = str(s).split(), "", []
        for w in words:
            trial = (line + " " + w).strip()
            if fitz.get_text_length(trial, fontname=font, fontsize=size) > width and line:
                lines.append(line)
                line = w
            else:
                line = trial
        lines.append(line)
        for ln in lines:
            self._room(size + gap)
            self.page.insert_text((40 + indent, self.y + size), ln, fontsize=size, fontname=font, color=color)
            self.y += size + gap

    def rule(self) -> None:
        self._room(10)
        self.page.draw_line((40, self.y + 4), (555, self.y + 4), color=(0.85, 0.85, 0.82), width=0.6)
        self.y += 12

    def badge(self, label: str, color) -> None:
        self._room(16)
        w = fitz.get_text_length(label, fontname="hebo", fontsize=8) + 10
        r = fitz.Rect(40, self.y, 40 + w, self.y + 13)
        self.page.draw_rect(r, color=color, fill=color)
        self.page.insert_text((45, self.y + 9.5), label, fontsize=8, fontname="hebo", color=(1, 1, 1))


def build_report(result: dict, resume: str, job_description: str) -> bytes:
    w = _Writer()
    # header band
    w.page.draw_rect(fitz.Rect(0, 0, 595, 34), color=INK, fill=INK)
    w.page.insert_text((40, 22), "Profiloe", fontsize=14, fontname="hebo", color=LIME)
    w.page.insert_text((420, 22), time.strftime("%d %b %Y, %H:%M"), fontsize=9, fontname="helv", color=(0.8, 0.8, 0.8))
    w.y = 52
    w.text("Resume-job suitability report", size=16, bold=True)
    w.text(f"Candidate: {candidate_name(resume)}    Job: {result.get('meta', {}).get('job_title_guess') or 'not stated'}",
           size=10, color=GREY, gap=10)

    if result.get("status") != "ok":
        w.text("This input could not be scored: " + result.get("error", {}).get("message", "unknown error"), size=11)
        return w.doc.tobytes()

    p, c = result["probabilities"], result["confidence"]
    w.text(f"Matching score: {result['matching_score']:.0f}/100      Suitability: {result['suitability']}", size=13, bold=True)
    w.text(f"Probabilities - Unsuitable {p['Unsuitable']:.0%}, Partially Suitable {p['Partially Suitable']:.0%}, "
           f"Suitable {p['Suitable']:.0%}. Confidence: {c['level']} ({c['note']})", size=9.5, color=GREY)
    band = result.get("score_band", {})
    if band:
        mix = band.get("observed_label_mix_on_unseen_jds", {})
        w.text(f"Score band {band['range']} ({band['meaning']}): on job descriptions the model never saw, pairs in this band were "
               + ", ".join(f"{v:.0%} {k}" for k, v in mix.items()) + ".", size=9.5, color=GREY, gap=8)
    w.rule()

    w.text("Why this score", size=12, bold=True)
    att = result["explanation"]["model_attribution"]
    w.text(att["narrative"], size=9.5)
    for f in att.get("top_feature_effects", [])[:4]:
        w.text(f"- {f['label']}: {f['value']} (typical {f['typical_value']}) -> {f['effect_on_score']:+.1f} points", size=9, color=GREY, indent=8)
    w.rule()

    w.text("Requirement checks", size=12, bold=True)
    rows = result["matched_skills"] + result["missing_mandatory_requirements"] + result["missing_preferred_skills"]
    seen = set()
    for r in rows:
        key = (r["requirement"], r["importance"])
        if key in seen:
            continue
        seen.add(key)
        w.badge(r["status"].replace("_", " "), STATUS_COLOR.get(r["status"], GREY))
        w.y -= 0.5
        w.text(f"{r['requirement']}  ({r['importance']} {r['type']})", size=9.5, bold=True, indent=118, gap=2)
        ev = r.get("evidence_in_resume")
        if ev and r["status"] == "MATCHED":
            w.text(f"Resume: \"{ev[:180]}\"", size=8.5, color=GREY, indent=118, gap=6)
        elif r["status"] == "NOT_FOUND":
            # the closest line is shown only as context, never as evidence
            w.text("Not shown in the resume" + (f" (closest line, below the match threshold: \"{ev[:90]}\")" if ev else "."),
                   size=8.5, color=GREY, indent=118, gap=6)
        elif ev:
            w.text(str(ev)[:180], size=8.5, color=GREY, indent=118, gap=6)
        else:
            w.y += 4
    w.rule()

    e, q = result["experience_assessment"], result["qualification_assessment"]
    w.text("Experience and education", size=12, bold=True)
    yrs = lambda v: f"{v:g} years" if isinstance(v, (int, float)) else None
    w.text(f"Experience: required {yrs(e.get('required_years')) or 'not stated'}, candidate {yrs(e.get('candidate_years')) or 'not found'} "
           f"-> {e['status'].replace('_', ' ').lower()}. {e.get('detail') or ''}", size=9.5)
    w.text(f"Education: required {q.get('required_level') or 'not stated'}, candidate {q.get('candidate_level') or 'not found'} "
           f"-> {q['status'].replace('_', ' ').lower()}.", size=9.5)
    if result.get("warnings"):
        w.rule()
        w.text("Warnings", size=12, bold=True)
        for wn in result["warnings"]:
            w.text("- " + wn["message"], size=9, color=GREY)
    w.rule()
    w.text("Generated by Profiloe (TalentLens ML model: calibrated Logistic Regression). Scores support screening decisions; "
           "they don't replace them.", size=8, color=GREY)
    return w.doc.tobytes()
