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
The API only calls predict() / ask(); neither changes a prediction.
"""
from __future__ import annotations

import threading

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from talentlens.assistant.assistant import SUGGESTED, ask
from talentlens.config import ROOT
from talentlens.inference.predict import _artifacts, predict, warm_up
from talentlens.nlp.pdf_reader import PDFReadError, pdf_to_text

UI_DIR = ROOT / "ui"
MAX_UPLOAD = 5 * 1024 * 1024  # 5 MB

app = FastAPI(title="TalentLens AI", version="1.0",
              description="Resume-job suitability prediction (ML model + evidence ledger + explanations).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")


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
            "calibration": card.get("calibration")}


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


@app.get("/api/assistant/suggestions")
def suggestions() -> list[str]:
    return SUGGESTED


@app.post("/api/ask")
def ask_endpoint(req: AskRequest) -> dict:
    """Grounded Q&A about one resume + JD. Read-only: never changes the prediction."""
    _ready.wait(timeout=120)
    return ask(req.resume, req.job_description, req.question)
