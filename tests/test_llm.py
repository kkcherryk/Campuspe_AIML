"""AI suggestions layer: de-identification and the grounding checks, with a fake LLM (no key or network needed)."""
import json

import pytest
from fastapi.testclient import TestClient

import talentlens.assistant.llm as llm
from talentlens.api.app import app
from talentlens.inference.predict import predict

RESUME = """Aarav Mehta
aarav.mehta@gmail.com | +91 98765 43210 | linkedin.com/in/aarav
Summary
Data analyst with 4 years of experience using Python, SQL and Tableau.
Experience
Data Analyst, BrightCart Retail, 2021 - Present
- Built weekly sales reports in SQL for the regional managers
- Cleaned and analysed customer datasets in Python and pandas
Education
B.Sc. in Statistics, 2019"""
JD = "Data Analyst. Requirements: 3+ years in data analysis. Strong SQL, Python and Power BI. Machine learning is a plus."


@pytest.fixture(scope="module")
def result():
    return predict(RESUME, JD)


def test_redaction_removes_contact_details_and_name(result):
    f = llm.facts(result, RESUME)
    blob = json.dumps(f)
    for secret in ("aarav.mehta@gmail.com", "98765", "linkedin.com/in/aarav", "Aarav", "Mehta"):
        assert secret not in blob


def test_verify_drops_invented_gaps_and_rewrites(result):
    f = llm.facts(result, RESUME)
    missing = f["must_have_missing"] + f["nice_to_have_missing"]
    assert missing, "the test JD should leave at least one gap"
    raw = {
        "summary": "Solid analyst; add the missing BI tool.",
        "gaps": [{"skill": missing[0], "why": "Listed in the job."}, {"skill": "Kubernetes", "why": "invented"}],
        "suggestions": ["Add one dashboard project."],
        "rewrites": [
            {"before": "Built weekly sales reports in SQL for the regional managers",
             "after": "Automated weekly SQL sales reports for 6 regional managers, saving [X] hours a week"},
            {"before": "Built weekly sales reports in SQL for the regional managers",
             "after": f"Built {missing[0]} dashboards for managers"},           # adds a missing skill: inventing
            {"before": "Led a team of 40 engineers at Google", "after": "Led 40 engineers"},  # not in the resume
        ],
        "learning_plan": ["Do a short course"],
    }
    out = llm.verify(raw, f)
    assert [g["skill"] for g in out["gaps"]] == [missing[0]]
    assert len(out["rewrites"]) == 1 and "[X]" in out["rewrites"][0]["after"]


def test_unavailable_without_key(result, monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert llm.ai_suggestions(result, RESUME)["status"] == "unavailable"


def test_endpoint_with_fake_llm_and_report(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    reply = {"summary": "Good base for this role.", "suggestions": ["Show one Power BI dashboard."], "gaps": [],
             "rewrites": [], "learning_plan": ["Learn Power BI basics"], "strengths": ["SQL"]}
    monkeypatch.setattr(llm, "_call", lambda messages: (json.dumps(reply), "fake-model"))
    with TestClient(app) as c:
        a = c.post("/api/ai_suggestions", json={"resume": RESUME, "job_description": JD}).json()
        assert a["status"] == "ok" and a["model"] == "fake-model" and a["suggestions"]
        r = c.post("/api/report", json={"resume": RESUME, "job_description": JD, "ai": a})
        assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
        import fitz
        text = "".join(p.get_text() for p in fitz.open(stream=r.content, filetype="pdf"))
        assert "AI suggestions" in text and "Good base for this role." in text
