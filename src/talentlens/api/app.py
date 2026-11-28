"""TalentLens AI - web API + basic UI.

Run:   .venv\\Scripts\\python.exe -m uvicorn talentlens.api.app:app --port 8000
Open:  http://localhost:8000

Endpoints
  GET  /                  the UI (ui/index.html)
  GET  /api/health        {"status": "ok", "model_ready": bool, "model": ...}
  GET  /api/examples      hand-written challenge pairs (data/challenge/pairs.yaml) for one-click testing
  POST /api/predict       JSON {"resume": str, "job_description": str}           -> predict() output
  POST /api/predict_file  multipart: file (PDF or .txt resume) + job_description  -> predict() output (+ resume_text)
  GET  /api/assistant/suggestions   example questions
  POST /api/ask           JSON {"resume", "job_description", "question"} -> grounded answer (Module 8)
  POST /api/rank          multipart: files[] (PDF/.txt resumes) + job_description -> ranked shortlist
  POST /api/report        JSON {"resume", "job_description", "ai"?} -> PDF report of the prediction
  POST /api/ai_suggestions JSON {"resume", "job_description"} -> optional LLM advice from the checked evidence
  GET  /api/insights      model-insight numbers read from reports/ and models/
  GET  /figures/<name>    experiment figures from reports/figures
The API only calls predict() / ask(); neither changes a prediction. The UI is branded "Profiloe".
"""
from __future__ import annotations

import json
import re
import threading

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from talentlens.api.report import build_report, candidate_name
from talentlens.assistant.assistant import SUGGESTED, _cached_predict, ask
from talentlens.assistant.llm import ai_suggestions
from talentlens.assistant.llm import configured as ai_configured
from talentlens.assistant.llm import facts as ai_facts
from talentlens.assistant.llm import verify as verify_ai
from talentlens.config import ROOT
from talentlens.inference.predict import _artifacts, predict, warm_up
from talentlens.nlp.pdf_reader import PDFReadError, pdf_to_text

UI_DIR = ROOT / "ui"
MAX_UPLOAD = 5 * 1024 * 1024  # 5 MB

app = FastAPI(title="Profiloe (TalentLens ML)", version="2.0",
              description="Resume-job suitability prediction (ML model + evidence ledger + explanations).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"],
                   expose_headers=["Content-Disposition"])  # lets a front end on another host read the PDF filename
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")
app.mount("/figures", StaticFiles(directory=ROOT / "reports" / "figures"), name="figures")


@app.middleware("http")
async def no_stale_ui(request, call_next):
    """Make browsers revalidate the page and its JS/CSS, so a UI update is never hidden behind an old cached copy."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-cache"
    return response

_ready = threading.Event()


def _warm() -> None:
    warm_up()
    _ready.set()


@app.on_event("startup")
def _startup() -> None:
    # load the model + MiniLM in the background so the server answers immediately
    threading.Thread(target=_warm, daemon=True).start()


class PredictRequest(BaseModel):
    resume: str = Field(..., description="Resume as plain text")
    job_description: str = Field(..., description="Job description as plain text")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    card = _artifacts()["card"] if _ready.is_set() else {}
    return {"status": "ok", "model_ready": _ready.is_set(), "model": card.get("model"),
            "calibration": card.get("calibration"), "ai_suggestions": ai_configured()}


@app.get("/api/examples")
def examples() -> dict:
    pairs = yaml.safe_load((ROOT / "data" / "challenge" / "pairs.yaml").read_text(encoding="utf-8"))
    return {k: {"resume": v["resume"], "job_description": v["jd"]} for k, v in pairs.items()}


@app.post("/api/predict")
def predict_text(req: PredictRequest) -> dict:
    _ready.wait(timeout=120)
    return predict(req.resume, req.job_description)


@app.post("/api/predict_file")
async def predict_file(file: UploadFile = File(...), job_description: str = Form(...)) -> dict:
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large (max 5 MB).")
    _ready.wait(timeout=120)
    name = (file.filename or "").lower()
    if name.endswith(".txt"):
        text = data.decode("utf-8", errors="replace")
    else:
        try:
            text = pdf_to_text(data)
        except PDFReadError as e:
            return {"status": "error", "error": {"code": "INVALID_PDF", "message": str(e)}}
    out = predict(text, job_description)
    out["resume_text"] = text  # returned so the assistant can answer questions about an uploaded resume
    return out


class AskRequest(BaseModel):
    resume: str
    job_description: str
    question: str


@app.post("/api/rank")
async def rank(files: list[UploadFile] = File(...), job_description: str = Form(...)) -> dict:
    """Score several resumes (PDF or .txt) against ONE job and return them best-first."""
    if len(files) > 25:
        raise HTTPException(413, "At most 25 resumes per ranking.")
    _ready.wait(timeout=120)
    rows = []
    for f in files:
        data = await f.read()
        name = f.filename or "resume"
        if len(data) > MAX_UPLOAD:
            rows.append({"file": name, "status": "error", "error": "File too large (max 5 MB)."})
            continue
        try:
            text = data.decode("utf-8", errors="replace") if name.lower().endswith(".txt") else pdf_to_text(data)
        except PDFReadError as e:
            rows.append({"file": name, "status": "error", "error": str(e)})
            continue
        out = predict(text, job_description)
        if out.get("status") != "ok":
            rows.append({"file": name, "status": "error", "error": out["error"]["message"]})
            continue
        mand = [m for m in out["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar")]
        n_mand = len(mand) + sum(1 for m in out["matched_skills"] if m["importance"] == "mandatory")
        rows.append({"file": name, "status": "ok", "candidate": candidate_name(text, fallback=name.rsplit(".", 1)[0]),
                     "matching_score": out["matching_score"], "suitability": out["suitability"],
                     "confidence": out["confidence"]["level"],
                     "mandatory_matched": n_mand - len(mand), "mandatory_total": n_mand,
                     "experience": out["experience_assessment"]["status"],
                     "top_missing": [m["requirement"] for m in mand][:4], "resume_text": text})
    ok = sorted([r for r in rows if r["status"] == "ok"], key=lambda r: -r["matching_score"])
    for i, r in enumerate(ok, 1):
        r["rank"] = i
    return {"status": "ok", "ranked": ok, "errors": [r for r in rows if r["status"] != "ok"]}


class ReportRequest(BaseModel):
    resume: str
    job_description: str
    ai: dict | None = None  # AI suggestions the page already fetched; re-verified below, never trusted as is


@app.post("/api/ai_suggestions")
def ai_suggestions_endpoint(req: PredictRequest) -> dict:
    """Optional AI-written advice from the checked evidence (see assistant/llm.py). Never changes the score."""
    _ready.wait(timeout=120)
    return ai_suggestions(_cached_predict(req.resume, req.job_description), req.resume)


@app.post("/api/report")
def report(req: ReportRequest) -> Response:
    """PDF summary of the prediction for this pair (re-computed server side, never taken from the client)."""
    _ready.wait(timeout=120)
    result = predict(req.resume, req.job_description)
    ai = None
    if req.ai and result.get("status") == "ok":
        ai = verify_ai(req.ai, ai_facts(result, req.resume))  # same grounding checks as a fresh AI reply
    pdf = build_report(result, req.resume, req.job_description, ai=ai)
    name = re.sub(r"[^A-Za-z0-9]+", "_", candidate_name(req.resume)).strip("_") or "candidate"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="profiloe_report_{name}.pdf"'})


@app.get("/api/insights")
def insights() -> dict:
    """Model-insight numbers for the UI, read straight from the files the scripts wrote (nothing hard-coded)."""
    def load(p):
        f = ROOT / p
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    ev, card = load("reports/metrics/evaluation.json"), load("models/model_card.json")
    cmp_, conf = load("reports/metrics/model_comparison.json"), load("models/conformal.json")
    beh, expl = load("reports/metrics/behaviour.json"), load("reports/metrics/explainability.json")
    lat = load("reports/metrics/latency.json")
    keyword = cmp_.get("test", {}).get("baseline_keyword_lr", {}).get("macro_f1")
    return {
        "model": card.get("model"), "calibration": card.get("calibration"),
        "test": {k: ev.get("test", {}).get(k) for k in ("macro_f1", "accuracy", "roc_auc_ovr", "ece", "log_loss")},
        "strict": {k: ev.get("strict", {}).get(k) for k in ("macro_f1", "roc_auc_ovr", "ece")},
        "external": {k: ev.get("external", {}).get(k) for k in ("roc_auc_score_match_vs_random_jd", "spearman_score_vs_gpt4o")},
        "keyword_baseline_macro_f1": keyword,
        "models": {n: {"cv_macro_f1": v.get("cv_macro_f1_mean"), "cv_std": v.get("cv_macro_f1_std"),
                       "train_macro_f1": v.get("train_macro_f1_mean")} for n, v in cmp_.get("cv", {}).items()},
        "conformal": {"coverage_test": conf.get("test_coverage"), "target": conf.get("target_coverage"),
                      "set_sizes_test": conf.get("test_set_size_distribution")},
        "behaviour": {k: v.get("pass_rate") for k, v in beh.get("summary", {}).items()},
        "ranking_challenge": {"row_top1": beh.get("rank", {}).get("row_top1"), "mean_matching": beh.get("rank", {}).get("mean_matching"),
                              "mean_non_matching": beh.get("rank", {}).get("mean_non_matching")},
        "name_change_max_delta": beh.get("summary", {}).get("INV_name", {}).get("max_abs_delta"),
        "group_importance": expl.get("grouped_permutation_importance", {}),
        "latency_median_ms": lat.get("median_ms"),
        "slices_jd_family": ev.get("slices", {}).get("jd_family", []),
        "figures": [f"/figures/{n}" for n in ("04_model_comparison.png", "04_leakage.png", "06_confusion_matrices.png",
                                              "07_global_importance.png", "09_ranking_matrix.png", "06_by_job_family.png")
                    if (ROOT / "reports" / "figures" / n).exists()],
    }


@app.get("/api/assistant/suggestions")
def suggestions() -> list[str]:
    return SUGGESTED


@app.post("/api/ask")
def ask_endpoint(req: AskRequest) -> dict:
    """Grounded Q&A about one resume + JD. Read-only: never changes the prediction."""
    _ready.wait(timeout=120)
    return ask(req.resume, req.job_description, req.question)
