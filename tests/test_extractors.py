"""Unit tests for the basic extractors (taxonomy skills, experience, education, job family)."""
from talentlens.nlp.education import jd_required_level, resume_level
from talentlens.nlp.experience import dated_years, required_years, stated_years
from talentlens.nlp.job_family import job_family
from talentlens.nlp.taxonomy import get_matcher

m = get_matcher()


def skills(t):
    return set(m.extract(t))


# ---- skills: synonyms ----
def test_aliases_normalise():
    assert skills("Worked on ML and NLP using JS and React.js") >= {"Machine Learning", "Natural Language Processing", "JavaScript", "React"}


def test_cpp_csharp_dotnet_not_confused_with_c():
    s = skills("Languages: C++, C#, .NET, Python")
    assert {"C++", "C#", ".NET", "Python"} <= s
    assert "C" not in s


def test_single_letter_language_needs_context():
    assert "C" not in skills("Received grade C in chemistry. C-level stakeholders.")
    assert "C" in skills("Programming: C, Java, Python")
    assert "Go" not in skills("Go-getter who loves to Go above and beyond")


# ---- skills: false-positive guards ----
def test_common_words_are_not_skills():
    s = skills("I excel at teamwork; the rest of the team will react quickly to spark ideas. Spring 2019.")
    assert not s & {"Microsoft Excel", "REST APIs", "React", "Spark", "Spring Framework"}


def test_cv_is_not_computer_vision():
    assert "Computer Vision" not in skills("Please send your CV to HR")


def test_glued_section_headers():
    assert {"Python", "SQL"} <= skills("SkillsPython, SQL and Tableau")


def test_javascript_does_not_yield_java():
    assert "Java" not in skills("Expert in JavaScript and TypeScript")


# ---- experience ----
def test_stated_years():
    assert stated_years("Summary 7+ years of experience as a BI developer") == 7
    assert stated_years("Over 5 years of professional work in sales") == 5
    assert stated_years("Graduated 4 years ago from college") is None  # no experience context


def test_dated_years_merges_overlaps():
    t = "Analyst Jan 2015 - Dec 2018 ... Freelance 2017 - 2019 ... Engineer 2021 to 2023"
    assert dated_years(t) == 6.0  # 2015-2019 merged (4) + 2021-2023 (2)


def test_missing_experience_is_none_not_zero():
    assert stated_years("Motivated team player") is None
    assert dated_years("Motivated team player") is None


def test_required_years_takes_most_demanding():
    assert required_years("3-5 years of experience in Python. 7+ years of industry experience preferred") == 7


# ---- education ----
def test_resume_level_highest():
    assert resume_level("B.S. in Computer Science 2014, MBA 2018") == 4
    assert resume_level("No education listed") == 0


def test_massachusetts_and_ms_office_not_degrees():
    assert resume_level("Boston, MA. Skilled in MS Office and MS Excel") == 0


def test_jd_level_takes_minimum():
    assert jd_required_level("Bachelor's degree required; Master's degree preferred") == 3


def test_number_words_and_glued_education():
    assert stated_years("Electrical Foreman with thirteen years of experience") == 13
    assert resume_level("EducationBachelor of Science : Accounting") == 3


def test_glue_rule_is_really_lowercase_to_uppercase():
    # under IGNORECASE the glue rule must not let 'sql' match inside a lowercase word run
    assert "SQL" not in skills("nosqlish tooling")


# ---- job family ----
def test_job_family():
    assert job_family("Senior Accountant needed for month end close, GAAP") == "Accounting & Finance"
    assert job_family("We are hiring a Data Scientist to build machine learning models") == "Data & Analytics"
    assert job_family("Chef wanted for busy kitchen") == "Other"
    assert job_family("Certified Electrical Foreman with commercial construction projects") == "Engineering & Trades"
