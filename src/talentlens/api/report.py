"""Downloadable PDF report for the person being assessed (built with PyMuPDF; no extra dependency).

Written for a candidate, not a data scientist: a one-line verdict, what they already have, what is missing,
and one-line actions. It only re-states predict() output (score, label, requirement checks, experience and
education); model internals such as probabilities or Shapley values stay in the app and the docs.
"""
from __future__ import annotations

import re
import time

import fitz  # PyMuPDF

LIME = (0.83, 0.96, 0.26)
INK = (0.07, 0.08, 0.07)
GREY = (0.40, 0.42, 0.39)
LINE = (0.87, 0.87, 0.84)
GREEN, GREEN_BG = (0.10, 0.50, 0.25), (0.88, 0.96, 0.90)
RED, RED_BG = (0.75, 0.16, 0.16), (0.99, 0.91, 0.90)
AMBER, AMBER_BG = (0.70, 0.43, 0.02), (1.0, 0.95, 0.84)
LABEL_COLOR = {"Suitable": GREEN, "Partially Suitable": AMBER, "Unsuitable": RED}
VERDICT = {
    "Suitable": "Good fit: your resume shows most of what this role asks for.",
    "Partially Suitable": "Partial fit: you have a good base, with a few key gaps to close.",
    "Unsuitable": "Not a fit yet: important requirements for this role are missing from your resume.",
}
LEFT, RIGHT, BOTTOM = 48, 547, 790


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


def _latin(s: str) -> str:
    """The built-in PDF fonts cover Latin-1 only: swap the few typographic characters that aren't in it."""
    return (str(s).replace("—", "-").replace("–", "-").replace("’", "'").replace("‘", "'")
            .replace("“", '"').replace("”", '"').replace("…", "...").encode("latin-1", "replace").decode("latin-1"))


class _Page:
    def __init__(self):
        self.doc = fitz.open()
        self.page = self.doc.new_page()
        self.y = 50

    def room(self, h: float) -> None:
        if self.y + h > BOTTOM:
            self.page = self.doc.new_page()
            self.y = 50

    def text(self, s: str, size=10.5, color=INK, bold=False, x=LEFT, width=None, gap=4.5) -> None:
        font = "hebo" if bold else "helv"
        width = width or (RIGHT - x)
        words, line, lines = _latin(s).split(), "", []
        for w in words:
            trial = (line + " " + w).strip()
            if fitz.get_text_length(trial, fontname=font, fontsize=size) > width and line:
                lines.append(line)
                line = w
            else:
                line = trial
        lines.append(line)
        for ln in lines:
            self.room(size + gap)
            self.page.insert_text((x, self.y + size), ln, fontsize=size, fontname=font, color=color)
            self.y += size + gap

    def heading(self, s: str) -> None:
        self.y += 10
        self.room(40)
        self.text(s, size=13, bold=True, gap=8)

    def rule(self) -> None:
        self.room(14)
        self.page.draw_line((LEFT, self.y + 6), (RIGHT, self.y + 6), color=LINE, width=0.7)
        self.y += 14

    def chips(self, items: list[str], fg, bg, empty: str) -> None:
        if not items:
            self.text(empty, size=10, color=GREY)
            return
        x, h = LEFT, 19
        self.room(h + 6)
        for it in items:
            label = _latin(it)
            w = fitz.get_text_length(label, fontname="hebo", fontsize=9.5) + 18
            if x + w > RIGHT:
                x = LEFT
                self.y += h + 6
                self.room(h + 6)
            r = fitz.Rect(x, self.y, x + w, self.y + h)
            self.page.draw_rect(r, color=bg, fill=bg, radius=0.45)
            self.page.insert_text((x + 9, self.y + 13), label, fontsize=9.5, fontname="hebo", color=fg)
            x += w + 6
        self.y += h + 8

    def action(self, n: int, s: str) -> None:
        self.room(30)
        top = self.y
        self.page.draw_circle((LEFT + 9, top + 8), 9, color=INK, fill=INK)
        num = str(n)
        nw = fitz.get_text_length(num, fontname="hebo", fontsize=9.5)
        self.page.insert_text((LEFT + 9 - nw / 2, top + 11.5), num, fontsize=9.5, fontname="hebo", color=LIME)
        self.text(s, size=10.5, x=LEFT + 26, gap=4)
        self.y = max(self.y, top + 20) + 5


def _names(items) -> list[str]:
    seen, out = set(), []
    for m in items:
        if m["requirement"] not in seen:
            seen.add(m["requirement"])
            out.append(m["requirement"])
    return out


def _years(v) -> str:
    return f"{v:g} years" if isinstance(v, (int, float)) else "not stated"


def _actions(result: dict) -> list[str]:
    """Plain one-line next steps, most important first."""
    acts = []
    must = _names([m for m in result["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar")])
    nice = _names(result["missing_preferred_skills"])
    e, q = result["experience_assessment"], result["qualification_assessment"]
    ctx = result["contextual_relevance"]
    for s in must[:3]:
        acts.append(f"Add {s} (must-have): show it with one project or result, or make it your next skill to learn.")
    if len(must) > 3:
        acts.append(f"Then work on the other must-haves: {', '.join(must[3:])}.")
    if e["status"] == "MISSING_INFO":
        acts.append(f"Write your total experience clearly (for example \"{_years(e.get('required_years')).replace('not stated', '2 years')} "
                    f"of experience in ...\") and add dates to each job, so it can be counted.")
    elif e["status"] == "CONFIRMED_MISMATCH":
        acts.append(f"The role asks for {_years(e.get('required_years'))} and your resume shows {_years(e.get('candidate_years'))}: "
                    f"lead with projects and internships, or apply to roles that ask for less experience.")
    if q["status"] == "MISSING_INFO":
        acts.append("Add an Education section with your degree, college and year.")
    elif q["status"] == "CONFIRMED_MISMATCH":
        acts.append(f"The role asks for a {q.get('required_level')} degree: list relevant certifications or coursework to balance it.")
    if not ctx.get("same_job_family", True):
        acts.append(f"Add a two-line summary at the top that connects your experience to {ctx.get('job_family', 'this kind of')} work.")
    if nice:
        one = len(nice[:4]) == 1
        acts.append(f"Bonus: mention {', '.join(nice[:4])} if you know {'it' if one else 'them'} "
                    f"({'it is' if one else 'they are'} nice-to-have for this role).")
    if not must:
        acts.insert(0, "You already cover the must-haves: make each point specific with numbers "
                       "(for example \"cut report time by 30%\") to stand out from other candidates.")
    return acts


def build_report(result: dict, resume: str, job_description: str, ai: dict | None = None) -> bytes:
    w = _Page()
    pg = w.page
    # header band
    pg.draw_rect(fitz.Rect(0, 0, 595, 40), color=INK, fill=INK)
    pg.draw_circle((LEFT + 8, 20), 7, color=LIME, width=2.6)
    pg.insert_text((LEFT + 22, 25), "Profiloe", fontsize=14, fontname="hebo", color=LIME)
    stamp = time.strftime("%d %b %Y")
    pg.insert_text((RIGHT - fitz.get_text_length(stamp, fontname="helv", fontsize=9), 24), stamp,
                   fontsize=9, fontname="helv", color=(0.75, 0.75, 0.72))
    w.y = 62
    job = result.get("meta", {}).get("job_title_guess") or ""
    job = "the listed skills" if job.lower() in ("", "skills list") else job
    w.text("Your resume match report", size=20, bold=True, gap=8)
    w.text(f"{candidate_name(resume)}  ·  for {job}", size=11, color=GREY, gap=12)

    if result.get("status") != "ok":
        w.text("We couldn't read this resume or job description: " + result.get("error", {}).get("message", "unknown error"), size=11)
        w.text("Try pasting the text instead of uploading, or check that the job description lists its requirements.", size=10.5, color=GREY)
        return w.doc.tobytes()

    # score card
    label, score = result["suitability"], result["matching_score"]
    col = LABEL_COLOR.get(label, INK)
    top = w.y
    card = fitz.Rect(LEFT, top, RIGHT, top + 92)
    pg.draw_rect(card, color=(0.96, 0.96, 0.94), fill=(0.96, 0.96, 0.94), radius=0.12)
    pg.insert_text((LEFT + 18, top + 50), f"{score:.0f}", fontsize=40, fontname="hebo", color=INK)
    sw = fitz.get_text_length(f"{score:.0f}", fontname="hebo", fontsize=40)
    pg.insert_text((LEFT + 22 + sw, top + 50), "/ 100", fontsize=13, fontname="helv", color=GREY)
    pg.insert_text((LEFT + 150, top + 30), label, fontsize=16, fontname="hebo", color=col)
    bar = fitz.Rect(LEFT + 18, top + 66, LEFT + 128, top + 72)
    pg.draw_rect(bar, color=LINE, fill=LINE, radius=0.5)
    pg.draw_rect(fitz.Rect(bar.x0, bar.y0, bar.x0 + bar.width * max(0.03, score / 100), bar.y1), color=col, fill=col, radius=0.5)
    w.y = top + 38
    verdict = VERDICT.get(label, "")
    if label != "Suitable" and result["confidence"]["level"] != "high" and len(result["confidence"]["prediction_set"]) > 1:
        verdict += " It's a close call, so the steps below matter."
    w.text(verdict, size=10.5, x=LEFT + 150, width=RIGHT - LEFT - 168, gap=4)
    w.y = top + 104

    # at a glance
    must_have = [m for m in result["matched_skills"] if m["importance"] == "mandatory"]
    must_miss = [m for m in result["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar")]
    total = len(_names(must_have)) + len(_names(must_miss))
    e, q = result["experience_assessment"], result["qualification_assessment"]
    exp_line = {"MATCHED": f"meets the requirement ({_years(e.get('candidate_years'))} found)",
                "CONFIRMED_MISMATCH": f"below the requirement ({_years(e.get('candidate_years'))} vs {_years(e.get('required_years'))})",
                "MISSING_INFO": f"the job asks for {_years(e.get('required_years'))}; your resume doesn't say",
                "NO_REQUIREMENT_STATED": "no requirement stated in the job"}.get(e["status"], "")
    edu_line = {"MATCHED": f"meets the requirement ({q.get('candidate_level') or 'degree found'})",
                "CONFIRMED_MISMATCH": f"the job asks for {q.get('required_level')}; you have {q.get('candidate_level')}",
                "MISSING_INFO": f"the job asks for {q.get('required_level')}; no degree found in your resume",
                "NO_REQUIREMENT_STATED": "no requirement stated in the job"}.get(q["status"], "")
    w.heading("At a glance")
    for k, v in (("Must-have skills", f"{len(_names(must_have))} of {total} shown in your resume" if total else "none listed in the job"),
                 ("Experience", exp_line), ("Education", edu_line)):
        w.room(18)
        w.page.insert_text((LEFT, w.y + 10.5), k, fontsize=10.5, fontname="hebo", color=INK)
        w.text(v, size=10.5, x=LEFT + 120, gap=5)

    w.heading("What you already have")
    w.chips(_names(result["matched_skills"]), GREEN, GREEN_BG, "None of the job's listed skills were found in your resume yet.")

    w.heading("What's missing")
    w.text("Must-have", size=9.5, bold=True, color=GREY, gap=5)
    w.chips(_names(must_miss), RED, RED_BG, "Nothing: every must-have skill is in your resume.")
    nice = _names(result["missing_preferred_skills"])
    if nice:
        w.text("Nice to have", size=9.5, bold=True, color=GREY, gap=5)
        w.chips(nice, AMBER, AMBER_BG, "")

    w.heading("What to do next")
    for i, a in enumerate(_actions(result), 1):
        w.action(i, a)
    if ai and (ai.get("summary") or ai.get("rewrites") or ai.get("learning_plan")):
        w.heading("AI suggestions")
        if ai.get("summary"):
            w.text(ai["summary"], size=10.5, gap=6)
        for r in ai.get("rewrites", []):
            w.room(40)
            w.text("Instead of: " + r["before"], size=9.5, color=GREY, x=LEFT + 10, gap=3)
            w.text("Try: " + r["after"], size=10, bold=True, x=LEFT + 10, gap=7)
        if ai.get("learning_plan"):
            w.text("Learning plan", size=9.5, bold=True, color=GREY, gap=5)
            for i, step in enumerate(ai["learning_plan"], 1):
                w.text(f"{i}. {step}", size=10, x=LEFT + 10, gap=4)
        w.text("Written by an AI from the checked evidence above; the score comes from the ML model.", size=8.5, color=GREY)
    w.y += 4
    w.text("Only add skills you really have: the goal is to make your real experience easy to see.", size=9.5, color=GREY)

    w.y += 8
    w.rule()
    w.text("Made with Profiloe (profiloe.web.app). This is an estimate to help you prepare, not a hiring decision.",
           size=8.5, color=GREY)
    return w.doc.tobytes()
