"""End-to-end tests of predict(resume, job_description)."""
import json

import fitz
import pytest

from talentlens.inference.predict import predict

RESUME = """Priya Sharma
Professional Summary
Data analyst with 4 years of experience building dashboards and machine learning models in Python and SQL.
Skills
Python, SQL, Pandas, Tableau, scikit-learn, Excel, statistics, A/B testing
Experience
Data Analyst, Acme Retail, Jan 2021 - Present
- Built churn prediction models with scikit-learn, improving retention by 8%.
- Automated weekly sales dashboards in Tableau and Power BI.
Junior Analyst, DataWorks, Jun 2019 - Dec 2020
- Wrote SQL queries and Excel reports for finance teams.
Education
B.Tech in Computer Science, 2019"""

JD_MATCH = """Data Scientist
Responsibilities: Build predictive models and analyse customer data to drive business decisions.
Requirements: 3+ years of experience in data science or analytics. Strong Python and SQL.
Experience with machine learning (scikit-learn). Bachelor's degree in Computer Science or Statistics required.
Experience with Spark or AWS is a plus. Knowledge of Airflow preferred."""

JD_NURSE = """Registered Nurse
Requirements: Active RN license required. 5+ years of clinical experience in an ICU. BLS and ACLS certification.
Patient care, EMR documentation (Epic), medication administration. Bachelor of Science in Nursing required."""

REQUIRED_KEYS = {"status", "matching_score", "suitability", "probabilities", "confidence", "matched_skills",
                 "missing_mandatory_requirements", "missing_preferred_skills", "experience_assessment",
                 "qualification_assessment", "contextual_relevance", "missing_information", "confirmed_mismatches",
                 "explanation", "warnings", "meta"}


@pytest.fixture(scope="module")
def match():
    return predict(RESUME, JD_MATCH)


def test_schema_and_json(match):
    assert match["status"] == "ok"
    assert REQUIRED_KEYS <= match.keys()
    json.dumps(match)  # must be JSON-serialisable
    assert 0 <= match["matching_score"] <= 100
    assert match["suitability"] in {"Suitable", "Partially Suitable", "Unsuitable"}
    assert abs(sum(match["probabilities"].values()) - 1) < 0.01


def test_strong_match_outranks_unrelated_job(match):
    nurse = predict(RESUME, JD_NURSE)
    assert match["matching_score"] > nurse["matching_score"] + 15
    assert nurse["suitability"] == "Unsuitable"


def test_matched_and_missing_skills(match):
    names = {m["requirement"] for m in match["matched_skills"]}
    assert {"Python", "SQL", "Machine Learning"} <= names
    pref_missing = {m["requirement"] for m in match["missing_preferred_skills"]}
    assert {"Spark", "Airflow"} <= pref_missing


def test_experience_and_education_assessed(match):
    assert match["experience_assessment"]["status"] == "MATCHED"
    assert match["experience_assessment"]["required_years"] == 3
    assert match["qualification_assessment"]["status"] == "MATCHED"


def test_model_attribution_is_exact_and_sensible(match):
    att = match["explanation"]["model_attribution"]
    contrib = att["group_contributions"]
    assert {"skills", "experience", "semantic"} <= contrib.keys()  # + "embedding_fit" only if the model uses embeddings
    # exact Shapley: contributions add up to (this score - typical score)
    assert abs(sum(contrib.values()) - (match["matching_score"] - att["typical_pair_score"])) < 0.2
    assert abs(att["additivity_check"]) < 1e-6
    # a strong match should be pushed up by its skills, not down
    assert contrib["skills"] > 0


def test_deterministic(match):
    again = predict(RESUME, JD_MATCH)
    for k in ("matching_score", "suitability", "probabilities"):
        assert again[k] == match[k]


def test_name_change_does_not_change_prediction(match):
    other = predict(RESUME.replace("Priya Sharma", "John Miller"), JD_MATCH)
    assert abs(other["matching_score"] - match["matching_score"]) < 0.5
    assert other["suitability"] == match["suitability"]


def test_missing_info_vs_confirmed_mismatch():
    no_years = RESUME.replace("4 years of experience", "experience").replace("Jan 2021 - Present", "").replace("Jun 2019 - Dec 2020", "")
    r = predict(no_years, JD_MATCH)
    assert r["experience_assessment"]["status"] == "MISSING_INFO"
    assert any(i["type"] == "experience" for i in r["missing_information"])
    senior = predict(RESUME, JD_MATCH.replace("3+ years", "10+ years"))
    assert senior["experience_assessment"]["status"] == "CONFIRMED_MISMATCH"
    assert any(i["type"] == "experience" for i in senior["confirmed_mismatches"])


def test_unfamiliar_skill_is_reported():
    r = predict(RESUME, JD_MATCH + " Experience with Dagster required.")
    reqs = {m["requirement"] for m in r["missing_mandatory_requirements"] + r["matched_skills"]}
    assert "Dagster" in reqs


def test_contradictory_experience_warning():
    r = predict(RESUME.replace("4 years of experience", "15 years of experience"), JD_MATCH)
    assert any(w["code"] == "CONTRADICTORY_EXPERIENCE" for w in r["warnings"])


def test_skill_list_job_description():
    # a recruiter pastes only a list of skills, with a typo and lowercase "ai" (found in UI testing)
    r = predict(RESUME, "data anyasis,machine learning,sql,ai")
    assert r["status"] == "ok"
    codes = {w["code"] for w in r["warnings"]}
    assert "JD_IS_SKILL_LIST" in codes
    matched = {m["requirement"] for m in r["matched_skills"]}
    assert {"Data Analysis", "Machine Learning", "SQL"} <= matched   # "anyasis" typo still matched
    required = matched | {m["requirement"] for m in r["missing_mandatory_requirements"]}
    assert "Artificial Intelligence" in required


@pytest.mark.parametrize("resume,jd,code", [
    ("", JD_MATCH, "EMPTY_RESUME"),
    (RESUME, "   ", "EMPTY_JOB_DESCRIPTION"),
    (None, JD_MATCH, "EMPTY_RESUME"),
    ("Python developer", JD_MATCH, "RESUME_TOO_SHORT"),
    (RESUME, "Python dev", "JOB_DESCRIPTION_TOO_SHORT"),
    ("Blorph snizzle wackadoo flibbity glarp zoodle flipsnort krabble zinktober whibberjank snarfle floopity "
     "blarm zazasquazzle grembo flunkbat wizzle schnork gribble snoofle blerp", JD_MATCH, "UNREADABLE_RESUME"),
])
def test_input_errors(resume, jd, code):
    r = predict(resume, jd)
    assert r["status"] == "error" and r["error"]["code"] == code
    json.dumps(r)


def _pdf(text: str) -> bytes:
    doc = fitz.open()
    y = 72
    page = doc.new_page()
    for line in text.splitlines():
        page.insert_text((50, y), line, fontsize=9)
        y += 12
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_resume_matches_text_resume(match):
    r = predict(_pdf(RESUME), JD_MATCH)
    assert r["status"] == "ok"
    assert abs(r["matching_score"] - match["matching_score"]) < 10


def test_invalid_pdf():
    r = predict(b"%PDF-1.4 broken", JD_MATCH)
    assert r["status"] == "error" and r["error"]["code"] == "INVALID_PDF"


def test_swapped_inputs_warned():
    r = predict(JD_MATCH + " We are looking for someone who will join our team. You will build models.", RESUME)
    codes = {w["code"] for w in r.get("warnings", [])}
    assert codes & {"INPUTS_LOOK_SWAPPED", "RESUME_LOOKS_LIKE_JD", "JD_LOOKS_LIKE_RESUME"}
