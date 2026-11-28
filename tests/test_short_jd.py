"""Short job descriptions: a real (if short) job ad must not be cut up as a skills list.

Regression for a JD pasted by a user: splitting it at commas produced fake requirements
("Collect", "clean", "Responsibilities:", "0-2 years") that were all marked missing."""
import pytest

from talentlens.inference.predict import predict
from talentlens.inference.validate import validate
from talentlens.nlp.requirements import parse_jd, skill_list_items

SHORT_AD = ("*2. Data Analyst*\n\n0-2 years\n\n*Responsibilities:*\n\n- Collect, clean, and analyse datasets.\n"
            "- Create dashboards and reports.\n- Identify trends and business insights.\n- Present findings to stakeholders.")
RESUME = """Aarav Mehta
Summary
Data analyst with 4 years of experience in data analysis using Python, SQL, Excel and Tableau dashboards.
Experience
Data Analyst, BrightCart Retail, 2021 - Present
- Built Tableau dashboards and weekly reports for regional managers
- Cleaned and analysed customer datasets in Python
Education
B.Sc. in Statistics, 2019"""


@pytest.mark.parametrize("jd", [
    SHORT_AD,
    "- Build REST APIs in Java.\n- Deploy services on AWS.\n- Write unit tests.",
    "Requirements: 3+ years of experience. Python, SQL.",
])
def test_short_job_ads_are_not_skill_lists(jd):
    assert skill_list_items(jd) is None


@pytest.mark.parametrize("jd,items", [
    ("data anyasis, machine learning, sql, ai", ["data anyasis", "machine learning", "sql", "ai"]),
    ("Skills: Python, SQL, Power BI, Excel", ["Python", "SQL", "Power BI", "Excel"]),
    ("Python\nSQL\nTableau", ["Python", "SQL", "Tableau"]),
])
def test_real_skill_lists_still_work(jd, items):
    assert skill_list_items(jd) == items


def test_no_fake_requirements_and_clean_title():
    req = parse_jd(SHORT_AD)
    assert req.title == "Data Analyst"
    r = predict(RESUME, SHORT_AD)
    names = {m["requirement"] for m in r["matched_skills"] + r["missing_mandatory_requirements"] + r["missing_preferred_skills"]}
    for junk in ("Collect", "clean", "Responsibilities:", "0-2 years", "and analyse datasets"):
        assert junk not in names
    assert "Data Analysis" in {m["requirement"] for m in r["matched_skills"]}


def test_skill_list_gets_one_note_not_a_contradiction():
    codes = [w["code"] for w in validate(RESUME, "communication, teamwork, leadership, problem solving").warnings]
    assert "JD_IS_SKILL_LIST" in codes and "NO_STRUCTURED_CONTENT" not in codes


def test_evidence_is_never_a_partial_word_or_contact_line():
    resume = RESUME.replace("Aarav Mehta\n", "Aarav Mehta\nMobile Number: +91 7000000000\nEmail: bi@example.com\n", 1) + "\nTools\nPower BI"
    r = predict(resume, "Data Analyst. Requirements: Business Intelligence, SQL and Power BI experience is required.")
    ev = {m["requirement"]: m["evidence_in_resume"] for m in r["matched_skills"]}
    assert "Power BI" in ev["Business Intelligence"]
    assert not any("Mobile" in e or "@" in e for e in ev.values())


def test_dates_and_skill_lines_are_still_quotable():
    from talentlens.features.profiles import _CONTACT
    for ok in ("Data Analyst, BrightCart, 2021 - 2024", "Git, GitHub, Docker", "Jan 2021 - Mar 2024, Python"):
        assert not _CONTACT.search(ok)
    for contact in ("Mobile: +91 98765 43210", "a.b@example.com", "github.com/someone"):
        assert _CONTACT.search(contact)
