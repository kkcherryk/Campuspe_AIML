"""AI tips: nothing but dictionary skill names may leave; nothing unverified may be said about the candidate."""
import json
import urllib.request

import fitz
import pytest
from fastapi.testclient import TestClient

import talentlens.assistant.llm as llm
from talentlens.api.app import app
from talentlens.inference.predict import predict
from talentlens.nlp.taxonomy import get_matcher

BODY = """
Zebulon Quark lives at 12 Canary Road Bengaluru 560001, zeb@canary.io, +91 98765 43210, github.com/zebq
Data analyst with 4 years of experience using Python, SQL and Tableau at CanaryCorp.
Experience
Data Analyst, CanaryCorp, 2021 - Present
- Built weekly sales reports in SQL for the regional managers
Education
B.Sc. in Statistics, Canary College, 2019"""
HEADERS = ["Zebulon Quark", "RESUME\nZebulon Quark", "zebulon quark", "Zebulon Quark | Analyst | Bengaluru",
           "Zebulon Quark, 12 Canary Road"]
JD = ("Data Analyst at SecretClient. Requirements: 3+ years in data analysis. Strong SQL, Python and Power BI. "
      "ZorgTool experience. Contact hr@secretclient.com. Machine learning is a plus.")
GOOD = {"skills": [{"skill": "Power BI", "why": "Teams use it to share dashboards.", "steps": ["Build a small dashboard."]}]}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    llm._visits.clear()
    llm._day.clear()
    llm._tips.clear()


class _Reply:
    def read(self):
        return json.dumps({"choices": [{"message": {"content": json.dumps(GOOD)}}]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("head", HEADERS)
def test_real_http_body_has_only_dictionary_skill_names(head, monkeypatch):
    sent = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: (sent.append(req.data.decode()), _Reply())[1])
    resume = head + BODY
    assert llm.ai_suggestions(predict(resume, JD), resume, JD, "v", True)["status"] == "ok"
    assert sent
    for body in sent:
        user = json.loads(json.loads(body)["messages"][1]["content"])
        assert set(user) == {"skills"} and set(user["skills"]) <= set(get_matcher().skills)
        for secret in ("zebulon", "quark", "canary", "560001", "98765", "zebq", "secretclient", "zorgtool", "regional"):
            assert secret not in body.lower()


def test_unknown_text_cannot_be_sent():
    with pytest.raises(ValueError):
        llm.build_messages(["Zebulon Quark"])


def test_invented_claims_are_dropped():
    raw = {"summary": "Ex-Google lead with a PhD", "strengths": ["x"], "rewrites": [{"before": "a", "after": "b"}], "skills": [
        {"skill": "Power BI", "why": "You led a team at Google.",
         "steps": ["Cut cost by 45%", "Your experience is strong", "Build a dashboard."]},
        {"skill": "Kubernetes", "why": "Useful.", "steps": []}, "junk", {"skill": "Power BI", "why": "dup"}]}
    assert llm.verify(raw, ["Power BI"]) == [{"skill": "Power BI", "why": "", "steps": ["Build a dashboard."]}]


def test_consent_key_and_limits(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "_call", lambda m: (calls.append(1), (json.dumps(GOOD), "fake"))[1])
    resume = HEADERS[0] + BODY
    r = predict(resume, JD)
    assert llm.ai_suggestions(r, resume, JD, "a", False)["status"] == "unavailable" and not calls
    assert [llm.ai_suggestions(r, resume, JD, "a", True)["status"] for _ in range(6)] == ["ok"] * 5 + ["unavailable"]
    monkeypatch.setenv("PROFILOE_AI_DAILY", "6")
    assert llm.ai_suggestions(r, resume, JD, "b", True)["status"] == "ok"
    assert llm.ai_suggestions(r, resume, JD, "c", True)["status"] == "unavailable" and len(calls) == 6
    monkeypatch.delenv("NVIDIA_API_KEY")
    assert llm.ai_suggestions(r, resume, JD, "d", True)["status"] == "unavailable"


def test_endpoint_and_pdf_ignore_browser_text(monkeypatch):
    monkeypatch.setattr(llm, "_call", lambda m: (json.dumps(GOOD), "fake"))
    pair = {"resume": HEADERS[0] + BODY, "job_description": JD}
    with TestClient(app) as c:
        def pdf(**k):
            data = c.post("/api/report", json={**pair, **k}).content
            return "".join(p.get_text() for p in fitz.open(stream=data, filetype="pdf"))

        assert c.post("/api/ai_suggestions", json=pair).json()["status"] == "unavailable"  # no consent
        assert "AI learning tips" not in pdf(include_ai=True)
        assert c.post("/api/ai_suggestions", json={**pair, "consent": True}).json()["status"] == "ok"
        text = pdf(include_ai=True, ai={"summary": "FORGED"})
        assert "AI learning tips" in text and "FORGED" not in text
        assert "AI learning tips" not in pdf()
