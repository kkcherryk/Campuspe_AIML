"""Module 8 assistant tests: grounding, separation from the prediction, intent routing."""
import re

import pytest
import yaml

from talentlens.assistant.assistant import ask, classify
from talentlens.config import ROOT
from talentlens.inference.predict import predict

PAIRS = yaml.safe_load((ROOT / "data" / "challenge" / "pairs.yaml").read_text(encoding="utf-8"))
R = PAIRS["data_analyst"]["resume"]
J = PAIRS["java_developer"]["jd"]


@pytest.mark.parametrize("q,intent", [
    ("Why did I receive this matching score?", "why_score"), ("Which skills are missing?", "missing_skills"),
    ("Why am I partially suitable?", "why_label"), ("How can I improve my resume?", "improve_resume"),
    ("Which skills should I learn first?", "learn_first"), ("Does my experience meet the job requirements?", "experience"),
    ("What interview questions might this job involve?", "interview"),
    ("Explain the job description in simple language.", "explain_jd"),
    ("Did I mention machine learning projects?", "evidence"),
])
def test_assignment_questions_route_correctly(q, intent):
    assert classify(q)[0] == intent


def test_asking_never_changes_the_prediction():
    before = predict(R, J)
    for q in ["How can I improve my resume?", "Which skills should I learn first?", "Why did I receive this matching score?"]:
        a = ask(R, J, q)
        assert a["status"] == "ok"
    after = predict(R, J)
    assert after["matching_score"] == before["matching_score"] and after["suitability"] == before["suitability"]


def test_missing_skills_answer_only_names_real_requirements():
    p = predict(R, J)
    allowed = {m["requirement"] for m in p["missing_mandatory_requirements"] + p["missing_preferred_skills"]}
    a = ask(R, J, "Which skills are missing?")["answer"]
    listed = set()
    for line in a.splitlines():
        m = re.match(r"\*\*(Mandatory|Preferred).*?:\*\* (.+)\.$", line)
        if m and m.group(2) != "none":
            listed |= {s.strip() for s in m.group(2).split(",")}
    assert listed and listed <= allowed  # nothing invented


def test_score_explanation_quotes_the_real_score():
    p = predict(R, J)
    a = ask(R, J, "Why did I receive this matching score?")["answer"]
    assert f"{p['matching_score']:.0f}/100" in a


def test_unavailable_information_is_stated():
    no_dates = re.sub(r"\b\d+ years of", "", R)
    no_dates = re.sub(r"[A-Z][a-z]{2} 20\d\d - (Present|[A-Z][a-z]{2} 20\d\d)", "", no_dates)
    a = ask(no_dates, J, "Does my experience meet the job requirements?")["answer"]
    assert "can't be checked" in a or "doesn't state" in a


def test_off_topic_question_does_not_invent():
    a = ask(R, J, "what is the weather today")
    assert a["intent"] == "fallback_retrieval"


def test_improvement_never_suggests_lying():
    a = ask(R, J, "How can I improve my resume?")["answer"]
    assert "genuinely have" in a or "Never add" in a


def test_invalid_inputs_handled():
    assert ask("", J, "Why?")["status"] == "error"
    assert ask(R, J, "   ")["status"] == "error"
