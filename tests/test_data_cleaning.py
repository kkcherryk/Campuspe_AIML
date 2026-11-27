"""Unit tests for Module 1 cleaning utilities."""
from talentlens.data.clean import _key, normalize_text, redact_pii


def test_normalize_keeps_skill_punctuation():
    t = normalize_text("Skills:\tC++,  C#,  .NET\r\n\r\n\r\n\r\nNode.js")
    assert "C++" in t and "C#" in t and ".NET" in t and "Node.js" in t
    assert "\n\n\n" not in t and "\t" not in t


def test_normalize_handles_non_string():
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_normalize_unicode_ligatures_and_nbsp():
    assert normalize_text("ﬁnance team") == "finance team"


def test_redact_email_phone_url():
    t = redact_pii("Mail john.doe+x@gmail.com, call +91 98765 43210, see linkedin.com/in/john")
    assert "[EMAIL]" in t and "[PHONE]" in t and "[URL]" in t
    assert "gmail" not in t and "98765" not in t


def test_redact_keeps_years_and_date_ranges():
    t = redact_pii("Data Analyst 2019-2023, 5+ years, GPA 8.5/10")
    assert t == "Data Analyst 2019-2023, 5+ years, GPA 8.5/10"


def test_duplicate_key_ignores_case_and_spacing():
    assert _key("Python  Developer\n") == _key("python developer")
    assert _key("python developer") != _key("java developer")
