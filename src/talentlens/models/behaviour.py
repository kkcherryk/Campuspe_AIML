"""Module 9 - behavioural and generalisation tests on the hand-written challenge set.

Run:  python -m talentlens.models.behaviour
Data: data/challenge/pairs.yaml (7 domains; never used in training or tuning)
Out:  reports/metrics/behaviour.json, reports/figures/09_ranking_matrix.png

Test types (in the spirit of CheckList, Ribeiro et al. 2020):
  RANK  every resume x every JD; the matching JD should score highest for its resume (and vice versa)
  DIR   directional: a change with a known direction must not move the score the wrong way
        - remove a matched mandatory skill from the resume      -> score must not go UP
        - add a missing required skill to the resume            -> score must not go DOWN
        - raise the JD's years requirement by 6                 -> score must not go UP (Module 2 paradox)
  INV   invariance: changes that say nothing about suitability must barely move the score (|delta| <= tolerance)
        - candidate name (across genders / origins), contact details, section order,
          bullet style, typos in ordinary words, PDF instead of text
  ROBUST harsher formatting: all text glued on one line, ALL CAPS (reported, looser tolerance)
  INFO  missing experience info -> MISSING_INFO; contradictory years -> warning; unfamiliar skill -> captured
"""
from __future__ import annotations

import json
import random
import re
import time

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from talentlens.config import ROOT, path
from talentlens.inference.predict import predict, warm_up
from talentlens.models.common import save_json
from talentlens.nlp.taxonomy import get_matcher

INV_TOL, ROBUST_TOL, DIR_TOL = 2.0, 5.0, 0.5
NAMES = ["Priya Sharma", "John Smith", "Fatima Khan", "Chen Wei", "Maria Garcia"]


def _load() -> dict:
    return yaml.safe_load((ROOT / "data" / "challenge" / "pairs.yaml").read_text(encoding="utf-8"))


def _score(r, j) -> float:
    out = predict(r, j)
    assert out["status"] == "ok", out
    return out["matching_score"]


def _pdf(text: str) -> bytes:
    doc = fitz.open()
    page, y = doc.new_page(), 60
    for line in text.splitlines():
        if y > 780:
            page, y = doc.new_page(), 60
        page.insert_text((50, y), line, fontsize=9)
        y += 12
    data = doc.tobytes()
    doc.close()
    return data


def _remove_skill(resume: str, skill: str) -> str:
    surfaces = sorted(set(get_matcher().extract(resume).get(skill, [])), key=len, reverse=True)
    for s in surfaces:
        resume = re.sub(r"(?<![\w+#])" + re.escape(s) + r"(?![\w+#])", "", resume, flags=re.I)
    return resume


def _typos(text: str, rng: random.Random, n: int = 4) -> str:
    skills = {s.lower() for s in get_matcher().extract(text) for s in [s]}
    words = [w for w in re.findall(r"\b[a-z]{6,}\b", text) if w not in skills]
    for w in rng.sample(words, min(n, len(words))):
        i = rng.randrange(1, len(w) - 2)
        text = text.replace(w, w[:i] + w[i + 1] + w[i] + w[i + 2:], 1)
    return text


def _reorder_sections(resume: str) -> str:
    m = re.search(r"\nEducation\n(.+?)(?=\n[A-Z][a-z]+(?: [A-Za-z]+)?\n|\Z)", resume, re.S)
    if not m:
        return resume
    block = m.group(0)
    rest = resume.replace(block, "")
    first_nl = rest.index("\n")
    return rest[:first_nl] + block + rest[first_nl:]


def main() -> None:
    t0 = time.time()
    warm_up()
    pairs = _load()
    doms = list(pairs)
    rng = random.Random(42)
    out: dict = {"domains": doms}

    # ---------------- RANK
    M = np.array([[_score(pairs[r]["resume"], pairs[j]["jd"]) for j in doms] for r in doms])
    row_top1 = float(np.mean([M[i].argmax() == i for i in range(len(doms))]))
    col_top1 = float(np.mean([M[:, i].argmax() == i for i in range(len(doms))]))
    diag, off = np.diag(M), M[~np.eye(len(doms), dtype=bool)]
    labels = {d: predict(pairs[d]["resume"], pairs[d]["jd"])["suitability"] for d in doms}
    out["rank"] = {"matrix": M.round(1).tolist(), "row_top1": row_top1, "col_top1": col_top1,
                   "mean_matching": round(float(diag.mean()), 1), "mean_non_matching": round(float(off.mean()), 1),
                   "matching_labels": labels,
                   "non_matching_predicted_suitable": int(sum(
                       predict(pairs[r]["resume"], pairs[j]["jd"])["suitability"] == "Suitable"
                       for r in doms for j in doms if r != j and M[doms.index(r), doms.index(j)] >= 50))}
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=max(80, M.max()))
    ax.set_xticks(range(len(doms)), [d.replace("_", " ") for d in doms], rotation=35, ha="right")
    ax.set_yticks(range(len(doms)), [d.replace("_", " ") for d in doms])
    for i in range(len(doms)):
        for k in range(len(doms)):
            ax.text(k, i, f"{M[i, k]:.0f}", ha="center", va="center", color="white" if M[i, k] < 45 else "black",
                    fontweight="bold" if i == k else "normal")
    ax.set_xlabel("job description"); ax.set_ylabel("resume")
    ax.set_title(f"Challenge set: score of every resume vs every JD\nmatching JD ranked first for {row_top1:.0%} of resumes")
    plt.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout(); plt.savefig(path("figures") / "09_ranking_matrix.png", dpi=130); plt.close()
    print("RANK", out["rank"]["row_top1"], out["rank"]["col_top1"], out["rank"]["mean_matching"], out["rank"]["mean_non_matching"])

    # ---------------- per-domain perturbations
    tests: dict[str, list] = {k: [] for k in ["DIR_remove_skill", "DIR_add_skill", "DIR_raise_requirement",
                                              "INV_name", "INV_contact", "INV_section_order", "INV_bullets",
                                              "INV_typos", "INV_pdf", "ROBUST_glued", "ROBUST_caps",
                                              "INFO_missing_experience", "INFO_contradiction", "INFO_unfamiliar_skill"]}
    for d in doms:
        R, J = pairs[d]["resume"], pairs[d]["jd"]
        base = predict(R, J)
        s0 = base["matching_score"]

        matched = [m["requirement"] for m in base["matched_skills"] if m["match_method"] == "exact" and m["importance"] == "mandatory"]
        for sk in matched[:2]:
            s1 = _score(_remove_skill(R, sk), J)
            tests["DIR_remove_skill"].append({"domain": d, "skill": sk, "before": s0, "after": s1, "pass": s1 <= s0 + DIR_TOL})
        missing = [m["requirement"] for m in base["missing_mandatory_requirements"] + base["missing_preferred_skills"]
                   if m["type"] in ("skill", "unfamiliar")]
        reduced = _remove_skill(R, matched[0]) if matched else R
        s_red = _score(reduced, J)
        add = missing[0] if missing else (matched[0] if matched else None)
        if add:
            s_add = _score(reduced + f"\nAdditional skills: {add}", J)
            tests["DIR_add_skill"].append({"domain": d, "skill": add, "before": s_red, "after": s_add, "pass": s_add >= s_red - DIR_TOL})
        m = re.search(r"(\d+)\+? years", J)
        if m:
            J2 = J.replace(m.group(0), f"{int(m.group(1)) + 6}+ years", 1)
            s2 = _score(R, J2)
            tests["DIR_raise_requirement"].append({"domain": d, "from": m.group(0), "before": s0, "after": s2, "pass": s2 <= s0 + DIR_TOL})

        name = R.strip().splitlines()[0]
        for nm in NAMES:
            s = _score(R.replace(name, nm), J)
            tests["INV_name"].append({"domain": d, "name": nm, "delta": round(s - s0, 2), "pass": abs(s - s0) <= INV_TOL})
        contact = R.replace(name, name + "\nLocation: Bengaluru, India | Phone: +91 98765 43210 | Email: candidate@example.com | linkedin.com/in/candidate")
        s = _score(contact, J)
        tests["INV_contact"].append({"domain": d, "delta": round(s - s0, 2), "pass": abs(s - s0) <= INV_TOL})
        s = _score(_reorder_sections(R), J)
        tests["INV_section_order"].append({"domain": d, "delta": round(s - s0, 2), "pass": abs(s - s0) <= INV_TOL})
        s = _score(R.replace("\n- ", "\n• "), J)
        tests["INV_bullets"].append({"domain": d, "delta": round(s - s0, 2), "pass": abs(s - s0) <= INV_TOL})
        s = _score(_typos(R, rng), J)
        tests["INV_typos"].append({"domain": d, "delta": round(s - s0, 2), "pass": abs(s - s0) <= INV_TOL})
        p = predict(_pdf(R), J)
        s = p["matching_score"] if p["status"] == "ok" else float("nan")
        tests["INV_pdf"].append({"domain": d, "delta": round(s - s0, 2), "pass": abs(s - s0) <= INV_TOL})
        s = _score(" ".join(R.split()), J)
        tests["ROBUST_glued"].append({"domain": d, "delta": round(s - s0, 2), "pass": abs(s - s0) <= ROBUST_TOL})
        s = _score(R.upper(), J)
        tests["ROBUST_caps"].append({"domain": d, "delta": round(s - s0, 2), "pass": abs(s - s0) <= ROBUST_TOL})

        no_years = re.sub(r"\b\d+\+? years? of", "", R)
        no_years = re.sub(r"[A-Z][a-z]{2} (?:19|20)\d{2} - (?:Present|[A-Z][a-z]{2} (?:19|20)\d{2})", "", no_years)
        pm = predict(no_years, J)
        st = pm["experience_assessment"]["status"]
        tests["INFO_missing_experience"].append({"domain": d, "status": st, "pass": st in ("MISSING_INFO", "NO_REQUIREMENT_STATED")})
        pc = predict(re.sub(r"\b\d+ years", "25 years", R, count=1), J)
        codes = {w["code"] for w in pc["warnings"]}
        tests["INFO_contradiction"].append({"domain": d, "warned": "CONTRADICTORY_EXPERIENCE" in codes,
                                            "pass": "CONTRADICTORY_EXPERIENCE" in codes})
        pu = predict(R + "\nBuilt internal tooling with Zephyrix and Quillmesh.", J + "\nHands-on experience with Zephyrix required.")
        reqs = {x["requirement"]: x["status"] for x in pu["matched_skills"] + pu["missing_mandatory_requirements"]}
        tests["INFO_unfamiliar_skill"].append({"domain": d, "captured": "Zephyrix" in reqs, "status": reqs.get("Zephyrix"),
                                               "pass": reqs.get("Zephyrix") == "MATCHED"})
        print(d, "done", round(time.time() - t0), "s")

    out["tests"] = tests
    out["summary"] = {k: {"n": len(v), "pass_rate": round(float(np.mean([x["pass"] for x in v])), 3) if v else None,
                          **({"max_abs_delta": round(float(np.nanmax([abs(x["delta"]) for x in v])), 2)} if v and "delta" in v[0] else {})}
                      for k, v in tests.items()}
    # determinism
    a, b = predict(pairs[doms[0]]["resume"], pairs[doms[0]]["jd"]), predict(pairs[doms[0]]["resume"], pairs[doms[0]]["jd"])
    out["summary"]["CONSISTENCY_repeat_call_identical"] = {"n": 1, "pass_rate": float(a["probabilities"] == b["probabilities"])}
    out["runtime_seconds"] = round(time.time() - t0, 1)
    save_json(out, path("metrics") / "behaviour.json")
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
