"""Module 3 tests: text cleaning, sections, JD parsing, PDF reading, ledger states, features."""
import math

import fitz
import pytest

from talentlens.features.ledger import MATCHED, MISMATCH, MISSING_INFO, NOT_FOUND, build_ledger
from talentlens.features.pair_features import FEATURES, compute_features
from talentlens.features.profiles import build_jd_profile, build_resume_profile
from talentlens.nlp.pdf_reader import PDFReadError, pdf_to_text
from talentlens.nlp.requirements import parse_jd
from talentlens.nlp.text_clean import chunks, jd_sections, resume_sections


# ---------------- sections & chunks ----------------
def test_glued_headers_are_split():
    s = resume_sections("SummaryData analyst with SQL.SkillsPython, SQL, TableauEducationBachelor of Science")
    assert {"summary", "skills", "education"} <= s.keys()
    assert "Bachelor" in s["education"] and "Python" in s["skills"]


def test_prose_word_is_not_a_header():
    s = resume_sections("Summary\nValuable Experience in data builds for commercial projects.")
    assert "experience" not in s


def test_skill_lists_become_separate_chunks():
    assert {"Python", "SQL", "Tableau", "Excel"} <= set(chunks("Python, SQL, Tableau, Excel"))


def test_jd_boilerplate_section_detected():
    s = jd_sections("Responsibilities: build APIs.\nBenefits: 401k and dental.\nRequirements: 3+ years of Java experience")
    assert "boilerplate" in s and "requirements" in s


# ---------------- JD requirements ----------------
JD = ("Responsibilities: Build data pipelines in Python and SQL.\n"
      "Requirements: 3+ years of experience with Airflow. Bachelor's degree required.\n"
      "Experience with Snowflake is a plus. Knowledge of Dagster preferred.\n"
      "Benefits: We offer health insurance and Excel training. Equal opportunity employer.")


def test_mandatory_vs_preferred_skills():
    r = parse_jd(JD)
    assert {"Python", "SQL", "Airflow"} <= set(r.mandatory_skills)
    assert "Snowflake" in r.preferred_skills and "Snowflake" not in r.mandatory_skills


def test_boilerplate_skills_ignored():
    r = parse_jd(JD)
    assert "Microsoft Excel" not in r.mandatory_skills and "Microsoft Excel" not in r.preferred_skills


def test_unknown_requirement_kept_as_text():
    r = parse_jd(JD)
    assert "Dagster" in r.unknown_preferred  # not in taxonomy, still captured


def test_short_slash_pairs_not_split():
    r = parse_jd("Requirements: knowledge of A/B testing and experience with Hibernate/JPA.")
    unknown = r.unknown_mandatory + r.unknown_preferred
    assert not any(u.startswith("B ") or u == "B testing" for u in unknown)
    assert "A/B Testing" in r.mandatory_skills  # taxonomy still finds it


def test_years_and_degree():
    r = parse_jd(JD)
    assert r.required_years == 3 and r.required_edu == 3


# ---------------- PDF ----------------
def _pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_text_extracted():
    assert "Python developer" in pdf_to_text(_pdf("Jane Doe - Python developer with 5 years of experience in SQL and AWS"))


@pytest.mark.parametrize("data,msg", [(b"", "empty"), (b"hello world", "not a PDF"), (_pdf(""), "scanned")])
def test_pdf_errors_are_clear(data, msg):
    with pytest.raises(PDFReadError, match=msg):
        pdf_to_text(data)


# ---------------- ledger states ----------------
JD2 = "Requirements: 5+ years of experience in Python and SQL. Bachelor's degree required."


@pytest.fixture(scope="module")
def jd2():
    return build_jd_profile(JD2)


def _status(ledger, kind):
    return next(i.status for i in ledger if i.kind == kind)


def test_experience_confirmed_mismatch(jd2):
    r = build_resume_profile("Summary\n2 years of experience as a Python developer using SQL.\nEducation\nB.S. in Computer Science")
    assert _status(build_ledger(r, jd2), "experience") == MISMATCH


def test_experience_missing_info(jd2):
    r = build_resume_profile("Summary\nPython developer using SQL.\nEducation\nB.S. in Computer Science")
    assert _status(build_ledger(r, jd2), "experience") == MISSING_INFO


def test_experience_matched(jd2):
    r = build_resume_profile("Summary\n7 years of experience in Python and SQL.\nEducation\nB.S. in Computer Science")
    assert _status(build_ledger(r, jd2), "experience") == MATCHED


def test_education_missing_vs_mismatch(jd2):
    no_edu = build_resume_profile("Summary\n7 years of experience in Python and SQL.")
    low_edu = build_resume_profile("Summary\n7 years of experience in Python and SQL.\nEducation\nHigh school diploma")
    assert _status(build_ledger(no_edu, jd2), "education") == MISSING_INFO
    assert _status(build_ledger(low_edu, jd2), "education") == MISMATCH


def test_missing_skill_is_not_found_not_mismatch(jd2):
    r = build_resume_profile("Summary\n7 years of experience in Python.\nEducation\nB.S. in Computer Science")
    sql = next(i for i in build_ledger(r, jd2) if i.requirement == "SQL")
    assert sql.status == NOT_FOUND


def test_synonym_found_by_taxonomy():
    j = build_jd_profile("Requirements: strong Machine Learning skills.")
    r = build_resume_profile("Summary\nBuilt ML models for churn prediction.")
    item = next(i for i in build_ledger(r, j) if i.requirement == "Machine Learning")
    assert item.status == MATCHED and item.method == "exact"


# ---------------- features ----------------
def test_feature_vector_complete_and_sane(jd2):
    r = build_resume_profile("Summary\n7 years of experience in Python and SQL.\nEducation\nB.S. in Computer Science")
    f = compute_features(r, jd2, build_ledger(r, jd2))
    assert list(f)[: len(FEATURES)] == FEATURES  # + report-only length features after them
    assert f["mand_exact_cov"] == 1.0 and f["exp_meets"] == 1.0 and f["edu_meets"] == 1.0
    assert -1.0 <= f["sim_doc"] <= 1.0


def test_missing_values_are_nan_with_flags(jd2):
    r = build_resume_profile("Summary\nPython and SQL developer.")
    f = compute_features(r, jd2, build_ledger(r, jd2))
    assert math.isnan(f["exp_gap"]) and f["cand_years_missing"] == 1.0
    assert math.isnan(f["edu_level"]) and f["edu_missing"] == 1.0
