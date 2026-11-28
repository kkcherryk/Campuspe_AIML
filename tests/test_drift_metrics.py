import numpy as np
from fastapi.testclient import TestClient

from talentlens.api.app import app
from talentlens.models.drift import MAJOR, STABLE, psi


def test_psi_same_shifted_and_missing():
    rng = np.random.default_rng(0)
    a = rng.normal(size=4000)
    assert psi(a, rng.normal(size=4000)) < STABLE
    assert psi(a, rng.normal(2, size=4000)) > MAJOR
    gone = rng.normal(size=4000)
    gone[:2000] = np.nan
    assert psi(a, gone) > MAJOR          # newly missing values count as drift
    assert psi([0, 0, 1, 1] * 500, [0, 1, 1, 1] * 500) > STABLE   # binary feature


def test_metrics_count_predictions_without_personal_data():
    resume = ("Zebulon Quark\nData analyst with 4 years of experience using Python, SQL and Tableau.\n"
              "Experience\nData Analyst, BrightCart, 2021 - Present\nEducation\nB.Sc. Statistics, 2019")
    jd = "Data Analyst. Requirements: 3+ years in data analysis. Strong SQL and Python. Dashboards in Tableau."
    total = lambda t: sum(float(x.split()[-1]) for x in t.splitlines() if x.startswith("profiloe_predictions_total{"))
    with TestClient(app) as c:
        before = total(c.get("/metrics").text)
        assert c.post("/api/predict", json={"resume": resume, "job_description": jd}).json()["status"] == "ok"
        c.post("/api/predict", json={"resume": "", "job_description": jd})
        c.get("/no/such/Zebulon")
        r = c.get("/metrics")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        assert total(r.text) == before + 1
        assert 'code="EMPTY_RESUME"' in r.text and 'route="/api/predict"' in r.text
        assert "Zebulon" not in r.text
        assert c.get("/api/insights").json()["drift"]["external"]["major"] > 0
