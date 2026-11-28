"""Tests for the FastAPI layer (the UI's backend)."""
import fitz
import pytest
from fastapi.testclient import TestClient

from talentlens.api.app import app

RESUME = """Aarav Mehta
Professional Summary
Data analyst with 4 years of experience using Python, SQL and Tableau.
Skills
Python, SQL, Pandas, Tableau, Excel, statistics
Experience
Data Analyst, BrightCart Retail, Mar 2021 - Present
Education
B.Sc. in Statistics, 2019"""
JD = ("Data Analyst. Requirements: 3+ years of experience in data analysis. Strong SQL and Python. "
      "Dashboards in Tableau. Bachelor's degree in Statistics.")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_index_and_static(client):
    assert client.get("/").status_code == 200
    assert client.head("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_health_and_examples(client):
    assert client.get("/api/health").json()["status"] == "ok"
    ex = client.get("/api/examples").json()
    assert "data_analyst" in ex and {"resume", "job_description"} <= ex["data_analyst"].keys()


def test_predict_json(client):
    r = client.post("/api/predict", json={"resume": RESUME, "job_description": JD}).json()
    assert r["status"] == "ok" and 0 <= r["matching_score"] <= 100


def test_predict_validation_error(client):
    r = client.post("/api/predict", json={"resume": "", "job_description": JD}).json()
    assert r["status"] == "error" and r["error"]["code"] == "EMPTY_RESUME"


def test_predict_missing_field_is_422(client):
    assert client.post("/api/predict", json={"resume": RESUME}).status_code == 422


def _pdf(text):
    doc = fitz.open()
    page, y = doc.new_page(), 60
    for line in text.splitlines():
        page.insert_text((50, y), line, fontsize=9)
        y += 12
    b = doc.tobytes()
    doc.close()
    return b


def test_predict_file_pdf_and_txt(client):
    pdf = client.post("/api/predict_file", files={"file": ("cv.pdf", _pdf(RESUME), "application/pdf")},
                      data={"job_description": JD}).json()
    txt = client.post("/api/predict_file", files={"file": ("cv.txt", RESUME.encode(), "text/plain")},
                      data={"job_description": JD}).json()
    assert pdf["status"] == "ok" and txt["status"] == "ok"
    assert abs(pdf["matching_score"] - txt["matching_score"]) < 5


def test_assistant_endpoints(client):
    assert len(client.get("/api/assistant/suggestions").json()) >= 8
    r = client.post("/api/ask", json={"resume": RESUME, "job_description": JD, "question": "Which skills are missing?"}).json()
    assert r["status"] == "ok" and r["intent"] == "missing_skills"


def test_predict_file_returns_text_for_assistant(client):
    r = client.post("/api/predict_file", files={"file": ("cv.txt", RESUME.encode(), "text/plain")},
                    data={"job_description": JD}).json()
    assert r["resume_text"].startswith("Aarav")


def test_predict_file_bad_pdf(client):
    r = client.post("/api/predict_file", files={"file": ("cv.pdf", b"garbage", "application/pdf")},
                    data={"job_description": JD}).json()
    assert r["error"]["code"] == "INVALID_PDF"


def test_rank_orders_best_first_and_reports_bad_files(client):
    weak = ("Meera Iyer\nProfessional Summary\nHead chef with 6 years of experience running busy restaurant kitchens.\n"
            "Skills\nMenu planning, food safety, inventory, staff training, cost control\n"
            "Experience\nHead Chef, Spice Route Restaurant, 2019 - Present\nEducation\nDiploma in Culinary Arts, 2017")
    files = [("files", ("chef.txt", weak.encode(), "text/plain")),
             ("files", ("aarav.txt", RESUME.encode(), "text/plain")),
             ("files", ("broken.pdf", b"not a pdf", "application/pdf"))]
    r = client.post("/api/rank", files=files, data={"job_description": JD}).json()
    assert r["status"] == "ok" and [c["rank"] for c in r["ranked"]] == [1, 2]
    assert r["ranked"][0]["candidate"] == "Aarav Mehta"
    assert r["ranked"][0]["matching_score"] >= r["ranked"][1]["matching_score"]
    assert len(r["errors"]) == 1 and r["errors"][0]["file"] == "broken.pdf"


def test_report_is_a_pdf(client):
    r = client.post("/api/report", json={"resume": RESUME, "job_description": JD})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert "profiloe_report_Aarav_Mehta.pdf" in r.headers["content-disposition"]
    text = "".join(p.get_text() for p in fitz.open(stream=r.content, filetype="pdf"))
    for section in ("What you already have", "What's missing", "What to do next"):
        assert section in text
    # written for the candidate: no model internals in the download
    for jargon in ("Shapley", "Probabilities", "typical pair", "macro-F1"):
        assert jargon not in text


def test_insights_and_figures(client):
    i = client.get("/api/insights").json()
    assert 0 < i["test"]["macro_f1"] < 1 and i["models"] and i["figures"]
    assert client.get(i["figures"][0]).status_code == 200
