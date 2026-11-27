"""Coarse job-family tagging for slicing analysis (EDA, per-category metrics).

Transparent keyword scoring: the opening of a document (where titles and summaries live)
counts 3x more than the rest. Returns "Other" when no family scores - we never force a
document into a family it does not belong to.
"""
from __future__ import annotations

import re

FAMILIES: dict[str, list[str]] = {
    "Software Engineering": ["software engineer", "software developer", "developer", "full stack", "full-stack",
                              "backend", "back-end", "frontend", "front-end", "web developer", "programmer",
                              "java developer", ".net developer", "devops", "site reliability", "cloud engineer",
                              "mobile developer", "android developer", "ios developer", "salesforce developer"],
    "Data & Analytics": ["data scientist", "data analyst", "data engineer", "machine learning", "analytics",
                          "business intelligence", "bi developer", "tableau", "statistical", "etl developer",
                          "data warehouse", "big data"],
    "QA & Testing": ["qa analyst", "qa engineer", "quality assurance", "test engineer", "tester", "sdet",
                     "automation testing", "test automation"],
    "Accounting & Finance": ["accountant", "accounting", "financial analyst", "finance", "auditor", "bookkeeper",
                              "controller", "cpa", "tax", "payroll", "accounts payable", "accounts receivable",
                              "investment", "banking"],
    "Sales & Marketing": ["sales", "marketing", "business development", "account executive", "account manager",
                           "brand", "digital marketing", "retail", "customer service", "sales associate"],
    "HR & Recruiting": ["human resources", "hr generalist", "hr manager", "recruiter", "talent acquisition",
                         "hr specialist", "payroll specialist"],
    "Project & Product Management": ["project manager", "program manager", "product manager", "product owner",
                                      "scrum master", "pmp", "business analyst", "operations manager"],
    "Engineering & Trades": ["electrical engineer", "mechanical engineer", "civil engineer", "hardware engineer",
                              "embedded", "fpga", "wireless engineer", "rf engineer", "manufacturing engineer",
                              "electrician", "electrical foreman", "construction manager", "field technician",
                              "electrical", "network engineer", "project engineer", "process engineer",
                              "hvac", "plumbing", "welding", "aviation", "automotive"],
    "Healthcare": ["nurse", "clinical", "healthcare", "medical", "patient", "pharmacy"],
    "Administrative": ["administrative assistant", "office manager", "receptionist", "executive assistant",
                        "office assistant", "clerk", "data entry"],
}
_COMPILED = {f: [re.compile(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", re.I) for k in kws] for f, kws in FAMILIES.items()}


def job_family(text: str, head_chars: int = 400) -> str:
    text = text or ""
    head = text[:head_chars]
    best, best_score = "Other", 0.0
    for fam, pats in _COMPILED.items():
        score = sum(3 * len(p.findall(head)) + len(p.findall(text)) for p in pats)
        if score > best_score:
            best, best_score = fam, score
    return best
