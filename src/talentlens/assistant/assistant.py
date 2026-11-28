"""Module 8 - TalentLens assistant: answers questions about ONE resume + JD + prediction.

Design rules (from the assignment):
  * Grounded: every statement comes from the resume text, the JD text or the predict() output.
    Quotes are shown as sources. Nothing about the candidate is invented.
  * Separate from the ML prediction: the assistant only READS predict() output. It never changes the
    score or label. "What-if" answers re-run predict() on an edited COPY of the resume and report the
    difference; the real prediction is untouched.
  * No paid API, no LLM writing answers: a small local LLM (qwen2.5 1.5B is installed on the dev machine)
    was considered and rejected for answer generation because small models invent facts easily.
  * Unavailable information is said explicitly ("the resume doesn't state ...").

How a question is answered:
  1. Intent: MiniLM embedding of the question vs. example questions per intent (nearest-centroid), with a
     few keyword overrides. Accuracy on a held-out labelled set is measured in tests / docs.
  2. Answer builder for that intent, using the prediction + ledger + retrieval over resume/JD chunks.
  3. Low intent confidence -> retrieval fallback: quote the most relevant resume/JD lines.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from talentlens.inference.predict import predict
from talentlens.nlp.semantic import default_embedder
from talentlens.nlp.text_clean import chunks

INTENTS: dict[str, list[str]] = {
    "why_score": ["Why did I receive this matching score?", "Why is my score so low?", "How was the score calculated?",
                  "What does my score mean?", "Explain my score", "why did I get this result",
                  "what affected my score the most", "why is the match percentage this value"],
    "why_label": ["Why am I partially suitable?", "Why am I unsuitable for this job?", "Why was I marked suitable?",
                  "Why this suitability label?", "why not fully suitable", "what decided the suitability",
                  "how confident is the prediction", "is this prediction reliable"],
    "missing_skills": ["Which skills are missing?", "What skills do I lack for this job?", "What requirements don't I meet?",
                       "Which mandatory skills am I missing?", "what is missing from my resume", "list the missing requirements",
                       "which skills did you not find"],
    "matched_skills": ["Which skills matched?", "What are my strengths for this role?", "Which requirements do I meet?",
                       "what did the resume match", "what am I good at for this job"],
    "improve_resume": ["How can I improve my resume?", "How do I increase my score?", "What should I change in my resume?",
                       "tips to make my resume better for this job", "how can I become suitable",
                       "what would raise my match score"],
    "learn_first": ["Which skills should I learn first?", "What should I study to qualify?", "What is the most important skill to learn?",
                    "which skill gap should I close first", "learning priority for this job", "what to learn next"],
    "experience": ["Does my experience meet the job requirements?", "Do I have enough years of experience?",
                   "How many years does the job need?", "is my experience sufficient", "am I experienced enough"],
    "education": ["Does my education meet the requirement?", "Is my degree enough for this job?", "What degree does the job need?",
                  "do I have the right qualification", "is my qualification sufficient"],
    "interview": ["What interview questions might this job involve?", "How should I prepare for the interview?",
                  "What could they ask me in the interview?", "give me practice interview questions",
                  "interview preparation for this role"],
    "explain_jd": ["Explain the job description in simple language.", "What is this job about?", "Summarise the job description",
                   "what does this role require", "what are the main responsibilities", "describe the job simply"],
    "evidence": ["Where does my resume mention Python?", "Do I have SQL experience?", "Did you find leadership in my resume?",
                 "show me where my resume talks about projects", "does my resume mention cloud"],
}
# Keyword rules run first, in order. Two were added after the held-out evaluation (docs/08_assistant.md):
# "learn" must not fire inside "machine learning", and "do I have / did I mention X" is an evidence lookup.
_KEYWORDS = [
    (re.compile(r"\binterview", re.I), "interview"),
    (re.compile(r"\b(learn(?!ing\b)|study|course|upskill)", re.I), "learn_first"),
    (re.compile(r"\b(improve|increase|raise|boost|better|stronger)\b.*\b(resume|cv|score|chance)", re.I), "improve_resume"),
    (re.compile(r"\b(degree|education|qualification|bachelor|master|academic)", re.I), "education"),
    (re.compile(r"\b(years?|experience|seniority)\b.*\b(enough|meet|sufficient|need)"
                r"|\b(enough|sufficient)\b.*\b(years?|experience)\b", re.I), "experience"),
    (re.compile(r"^\s*(do|did|does|is|are|where|have)\b.*\b(have|mention|mentioned|write|wrote|written|anywhere|talk|include)\b",
                re.I), "evidence"),
    (re.compile(r"\b(simple|simply|plain|summar|explain the job|about this (job|role))", re.I), "explain_jd"),
]
MIN_INTENT_SIM = 0.45


@lru_cache(maxsize=1)
def _intent_index():
    emb = default_embedder()
    names, vecs = [], []
    for name, examples in INTENTS.items():
        e = emb.encode(examples)
        c = e.mean(0)
        vecs.append(c / np.linalg.norm(c))
        names.append(name)
    return names, np.stack(vecs)


def classify(question: str) -> tuple[str, float]:
    """Nearest intent centroid in MiniLM space; keyword rules win when they fire."""
    for pat, name in _KEYWORDS:
        if pat.search(question):
            return name, 1.0
    names, C = _intent_index()
    q = default_embedder().encode([question])[0]
    sims = C @ q
    i = int(sims.argmax())
    return names[i], float(sims[i])


@lru_cache(maxsize=32)
def _cached_predict(resume: str, jd: str) -> dict:
    return predict(resume, jd)


def _retrieve(query: str, texts: list[tuple[str, str]], k: int = 3) -> list[dict]:
    """Most similar chunks to the query. texts = [(source, chunk)]."""
    if not texts:
        return []
    emb = default_embedder()
    q = emb.encode([query])[0]
    M = emb.encode([t for _, t in texts])
    sims = M @ q
    order = np.argsort(-sims)[:k]
    return [{"source": texts[i][0], "text": texts[i][1][:240], "similarity": round(float(sims[i]), 3)} for i in order]


def _names(items) -> list[str]:
    return [i["requirement"] for i in items]


def _fmt_list(xs: list[str]) -> str:
    return ", ".join(xs) if xs else "none"


# ------------------------------------------------------------------ answer builders
def _why_score(p, **_):
    att = p["explanation"]["model_attribution"]
    band = p["score_band"]
    parts = sorted(att["group_contributions"].items(), key=lambda t: -abs(t[1]))
    lines = [f"Your matching score is **{p['matching_score']:.0f}/100** ({band.get('meaning', '')}).",
             f"It is the model's expected suitability: 100 × (P(Suitable) + 0.5 × P(Partially Suitable)) = "
             f"100 × ({p['probabilities']['Suitable']:.2f} + 0.5 × {p['probabilities']['Partially Suitable']:.2f}).",
             f"Compared with a typical resume-job pair (score {att['typical_pair_score']:.0f}), these parts of your profile moved it:"]
    lines += [f"- {g.replace('_', ' ')}: {'+' if v >= 0 else ''}{v:.1f} points" for g, v in parts]
    top = att.get("top_feature_effects", [])[:3]
    if top:
        lines.append("The single biggest drivers were: " + "; ".join(
            f"{t['label']} ({'+' if t['effect_on_score'] >= 0 else ''}{t['effect_on_score']:.1f})" for t in top) + ".")
    if band.get("observed_label_mix_on_unseen_jds"):
        mix = band["observed_label_mix_on_unseen_jds"]
        lines.append(f"For context: on job descriptions the model never saw, pairs in the {band['range']} band were "
                     f"{mix['Suitable']:.0%} Suitable, {mix['Partially Suitable']:.0%} Partially Suitable and {mix['Unsuitable']:.0%} Unsuitable.")
    return lines


def _why_label(p, **_):
    c = p["confidence"]
    lines = [f"The model predicts **{p['suitability']}** (probabilities: " +
             ", ".join(f"{k} {v:.0%}" for k, v in p["probabilities"].items()) + ").",
             f"Confidence is **{c['level']}**: {c['note']}"]
    ev = p["explanation"]
    if ev.get("supporting_evidence"):
        lines.append("Evidence in your favour: " + "; ".join(ev["supporting_evidence"]) + ".")
    if ev.get("opposing_evidence"):
        lines.append("Evidence against: " + "; ".join(ev["opposing_evidence"]) + ".")
    if p["suitability"] == "Partially Suitable":
        lines.append("'Partially Suitable' means some requirements are evidenced and others are missing or not met. "
                     "The lists of missing requirements show exactly which.")
    lines.append("Note: the label comes from the trained model weighing all of this together, not from a fixed rule.")
    return lines


def _missing(p, **_):
    mand = [m for m in p["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar")]
    other = [m for m in p["missing_mandatory_requirements"] if m["type"] not in ("skill", "unfamiliar")]
    lines = [f"**Mandatory skills not found in your resume:** {_fmt_list(_names(mand))}.",
             f"**Preferred (nice-to-have) skills not found:** {_fmt_list(_names(p['missing_preferred_skills']))}."]
    for m in other:
        lines.append(f"**{m['type'].capitalize()}:** {m['requirement']} -> {m['status'].replace('_', ' ').lower()}"
                     f" ({m.get('evidence_in_resume') or 'no detail'}).")
    lines.append("'Not found' means the resume doesn't show it. It doesn't prove you lack the skill. "
                 "If you have it, say so explicitly in the resume.")
    return lines


def _matched(p, **_):
    m = p["matched_skills"]
    exact = [x["requirement"] for x in m if x["match_method"] == "exact"]
    sem = [f"{x['requirement']} (≈ \"{x['evidence_in_resume'][:60]}\")" for x in m if x["match_method"] == "semantic"]
    lines = [f"**Matched directly:** {_fmt_list(exact)}."]
    if sem:
        lines.append(f"**Matched by meaning (semantic):** {_fmt_list(sem)}.")
    e, q = p["experience_assessment"], p["qualification_assessment"]
    if e["status"] == "MATCHED":
        lines.append(f"Experience requirement met: {e['detail']}.")
    if q["status"] == "MATCHED":
        lines.append(f"Education requirement met: {q['detail']}.")
    return lines


def _what_if(resume: str, jd: str, p: dict, skills: list[str]) -> list[tuple[str, float]]:
    """Re-run the model with one skill added to a COPY of the resume; report the score change."""
    base = p["matching_score"]
    out = []
    for s in skills[:3]:
        alt = predict(resume + f"\nAdditional skills: {s}", jd)
        if alt.get("status") == "ok":
            out.append((s, round(alt["matching_score"] - base, 1)))
    return out


def _improve(p, resume="", jd="", **_):
    lines = []
    mand = _names([m for m in p["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar")])
    gains = _what_if(resume, jd, p, mand) if mand else []
    if gains:
        lines.append("**Only if you genuinely have them**, make these mandatory skills visible, ideally with a concrete example. "
                     "Estimated effect, from re-running the model on a copy of your resume:")
        lines += [f"- {s}: {'+' if g >= 0 else ''}{g} points" for s, g in sorted(gains, key=lambda t: -t[1])]
    e, q = p["experience_assessment"], p["qualification_assessment"]
    if e["status"] == "MISSING_INFO":
        lines.append("State your years of experience explicitly (e.g. \"5 years of experience in …\") and give dates for each job. "
                     "Right now the requirement can't be checked.")
    elif e["status"] == "CONFIRMED_MISMATCH":
        lines.append(f"Experience is below the requirement ({e['detail']}). That can't be fixed by wording. "
                     "Highlight relevant projects instead, or target roles with a lower requirement.")
    if q["status"] == "MISSING_INFO":
        lines.append("Add an Education section: the job asks for a degree and none was found.")
    if not p["contextual_relevance"]["same_job_family"]:
        lines.append(f"Your resume reads as **{p['contextual_relevance']['resume_job_family']}** while the job is "
                     f"**{p['contextual_relevance']['job_family']}**. A summary line that frames your experience for this role helps.")
    pref = _names(p["missing_preferred_skills"])
    if pref:
        lines.append(f"Nice-to-have skills you could mention if you have them: {_fmt_list(pref)}.")
    if not lines:
        lines.append("Your resume already covers the requirements the parser found. Keep the wording specific and quantified.")
    lines.append("Never add skills or experience you don't have; the goal is to make real evidence visible.")
    return lines


def _learn(p, resume="", jd="", **_):
    mand = _names([m for m in p["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar")])
    pref = _names(p["missing_preferred_skills"])
    if not mand and not pref:
        return ["No missing skills were found for this job, so there's nothing specific to prioritise from the job description."]
    gains = dict(_what_if(resume, jd, p, mand)) if mand else {}
    order = sorted(mand, key=lambda s: -gains.get(s, 0))
    lines = ["Suggested order, based on what the job marks as mandatory and the model's estimated score effect:"]
    lines += [f"{i}. **{s}** (mandatory{', about +' + str(gains[s]) + ' points' if s in gains else ''})" for i, s in enumerate(order, 1)]
    lines += [f"{len(order) + i}. {s} (preferred)" for i, s in enumerate(pref, 1)]
    return lines


def _experience(p, **_):
    e = p["experience_assessment"]
    if e["status"] == "NO_REQUIREMENT_STATED":
        return ["The job description doesn't state a years-of-experience requirement, so there's nothing to check it against.",
                f"Your resume shows {e['candidate_years']} years ({e['source']})." if e["candidate_years"] is not None
                else "Your resume doesn't state your years of experience either."]
    lines = [f"The job asks for **{e['required_years']:g}+ years**. "
             + (f"Your resume shows **{e['candidate_years']:g} years** ({e['source']})." if e["candidate_years"] is not None
                else "Your resume doesn't state years of experience or job dates, so it can't be checked (missing information, not a mismatch).")]
    lines.append({"MATCHED": "Verdict: requirement met.", "CONFIRMED_MISMATCH": f"Verdict: below the requirement ({e['detail']}).",
                  "MISSING_INFO": "Verdict: missing information."}.get(e["status"], ""))
    if e.get("note"):
        lines.append(e["note"])
    return lines


def _education(p, **_):
    q = p["qualification_assessment"]
    if q["status"] == "NO_REQUIREMENT_STATED":
        return ["The job description doesn't state a degree requirement.",
                f"Highest level found in your resume: {q['candidate_level'] or 'none found'}."]
    return [f"The job asks for a **{q['required_level']}** degree or higher. Highest level found in your resume: "
            f"**{q['candidate_level'] or 'none found'}**.",
            {"MATCHED": "Verdict: requirement met.", "CONFIRMED_MISMATCH": "Verdict: below the requirement.",
             "MISSING_INFO": "Verdict: missing information. Add your education to the resume."}.get(q["status"], "")]


_Q_TEMPLATES = {
    "skill": ["Walk me through a project where you used {x}. What was your role and what was the result?",
              "What's a hard problem you solved with {x}, and how did you debug it?"],
    "missing": ["This role needs {x}. How would you get up to speed with it, and what related experience do you have?"],
    "experience": ["The role asks for {x}. Which parts of your background are most relevant to that level?"],
}


def _interview(p, jd="", **_):
    matched = _names([m for m in p["matched_skills"] if m["importance"] == "mandatory"])[:3]
    missing = _names([m for m in p["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar")])[:2]
    lines = ["Likely questions, based only on this job's stated requirements:"]
    n = 1
    for s in matched:
        lines.append(f"{n}. {_Q_TEMPLATES['skill'][n % 2].format(x=s)}"); n += 1
    for s in missing:
        lines.append(f"{n}. {_Q_TEMPLATES['missing'][0].format(x=s)}"); n += 1
    e = p["experience_assessment"]
    if e.get("required_years"):
        lines.append(f"{n}. {_Q_TEMPLATES['experience'][0].format(x=str(int(e['required_years'])) + '+ years of experience')}"); n += 1
    resp = [c for c in chunks(jd) if len(c.split()) >= 6][:2]
    for r in resp:
        lines.append(f"{n}. The job says: \"{r[:110]}\". How have you done something similar?"); n += 1
    lines.append("Prepare a concrete example (situation, what you did, measurable result) for each one.")
    return lines


def _explain_jd(p, jd="", **_):
    from talentlens.nlp.requirements import parse_jd
    r = parse_jd(jd)
    resp = [c for c in chunks(jd) if len(c.split()) >= 6][:3]
    lines = [f"**Role:** {p['meta'].get('job_title_guess') or 'not stated clearly'} ({p['contextual_relevance']['job_family']})."]
    if resp:
        lines.append("**What you'd do:** " + " ".join(f"\"{x[:120]}\"" for x in resp))
    lines.append(f"**Must have:** {_fmt_list(list(r.mandatory_skills) + r.unknown_mandatory)}.")
    lines.append(f"**Nice to have:** {_fmt_list(list(r.preferred_skills) + r.unknown_preferred)}.")
    lines.append(f"**Experience:** {str(int(r.required_years)) + '+ years' if r.required_years else 'not stated'}. "
                 f"**Degree:** {p['qualification_assessment']['required_level'] or 'not stated'}.")
    lines.append("This summary is extracted from the job description text; nothing is added.")
    return lines


def _evidence(p, question="", resume="", jd="", **_):
    texts = [("resume", c) for c in chunks(resume) if len(c.split()) >= 2]
    hits = _retrieve(question, texts, k=3)
    good = [h for h in hits if h["similarity"] >= 0.35]
    if not good:
        return ["I couldn't find anything in your resume clearly related to that question."]
    return ["The most relevant lines in your resume:"] + [f"- \"{h['text']}\"" for h in good]


BUILDERS = {"why_score": _why_score, "why_label": _why_label, "missing_skills": _missing, "matched_skills": _matched,
            "improve_resume": _improve, "learn_first": _learn, "experience": _experience, "education": _education,
            "interview": _interview, "explain_jd": _explain_jd, "evidence": _evidence}


def ask(resume: str, job_description: str, question: str) -> dict:
    """Answer one question about this resume + JD. Read-only with respect to the prediction."""
    if not question or not question.strip():
        return {"status": "error", "answer": "Please type a question."}
    p = _cached_predict(resume, job_description)
    if p.get("status") != "ok":
        return {"status": "error", "answer": "There's no valid prediction for these inputs: " + p["error"]["message"]}
    intent, conf = classify(question)
    if conf < MIN_INTENT_SIM:
        texts = [("resume", c) for c in chunks(resume)] + [("job description", c) for c in chunks(job_description)]
        hits = [h for h in _retrieve(question, texts, k=4) if h["similarity"] >= 0.3]
        answer = (["I'm not sure what you're asking, so here are the most relevant lines from the resume and job description:"]
                  + [f"- ({h['source']}) \"{h['text']}\"" for h in hits]) if hits else \
                 ["I can only answer questions about this resume, this job description and the prediction. "
                  "Try one of the suggested questions."]
        return {"status": "ok", "intent": "fallback_retrieval", "intent_confidence": round(conf, 3), "answer": "\n".join(answer),
                "grounded_in": "resume and job description text"}
    lines = BUILDERS[intent](p, question=question, resume=resume, jd=job_description)
    return {"status": "ok", "intent": intent, "intent_confidence": round(conf, 3),
            "answer": "\n".join(x for x in lines if x),
            "grounded_in": "predict() output, evidence ledger, resume and job description text",
            "prediction_unchanged": {"matching_score": p["matching_score"], "suitability": p["suitability"]}}


SUGGESTED = ["Why did I receive this matching score?", "Which skills are missing?", "Why am I partially suitable?",
             "How can I improve my resume?", "Which skills should I learn first?",
             "Does my experience meet the job requirements?", "What interview questions might this job involve?",
             "Explain the job description in simple language."]
