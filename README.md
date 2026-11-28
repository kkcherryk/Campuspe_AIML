# Profiloe

**Resume ↔ job suitability prediction, with the evidence behind every score.**

**Live demo: https://profiloe.web.app** (front end on Firebase Hosting, API on Render's free tier at https://profiloe.onrender.com: the first request after a quiet spell takes about a minute while the API wakes up)

Give it a resume (text or PDF) and a job description. It returns:
- a **0–100 matching score**
- a **suitability label** (Suitable / Partially Suitable / Unsuitable)
- calibrated probabilities and a statistically backed **confidence level**
- matched and missing skills, experience and education checks
- a clear split between **missing information** and **confirmed mismatches**
- an explanation computed from the model itself

Built for the CampusPe AI/ML internship assignment.

The label and score come from a **trained, calibrated ML model**, not keyword rules or an LLM. The rule-based parts (skill extraction, the evidence ledger) produce the model's inputs and the human-readable evidence.

---

## Quick start

Requirements: Python 3.10+ (developed on 3.12, Windows, CPU only). No GPU, no paid API.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

The trained model is in `models/`, so you can predict straight away. On first use the MiniLM embedding model (about 80 MB) downloads from Hugging Face.

### Run the web UI

```powershell
.\.venv\Scripts\python.exe -m uvicorn talentlens.api.app:app --port 8000
```

Then open **http://localhost:8000**. The front end is called **Profiloe** (the ML project underneath is still TalentLens). It's a landing page with the working dashboard embedded in it. When the model is ready, the dashboard shows a demo analysis, marked "DEMO".

![Profiloe](design/app_full.png)

Dashboard views:
- **Analyze**: paste text or upload a PDF resume, paste a job description (or just a skill list), and click **Analyze match**. You get the score, label, confidence set, mandatory-skill coverage, a "why this score" chart (exact Shapley values, by group or by single feature), the requirement check, skills, and experience and education. The example chips load ready-made pairs, including a deliberate mismatch.
- **Evidence ledger**: every requirement with its status (matched / not found / missing info / mismatch), the resume line used as evidence, and the matching method. You can filter it by status and search it (press `/`).
- **Ask Profiloe**: the grounded assistant ("Why this score?", "Which skills should I learn first?", interview questions, …). It answers only from this resume, this job and the prediction.
- **Rank candidates**: drop up to 25 resumes (PDF or .txt) for one job and get a ranked shortlist with mandatory coverage and the main gaps. Click a row to open its full analysis.
- **History**: past analyses, stored only in your browser (localStorage), which you can reopen with one click.
- **AI suggestions** (optional): an LLM on NVIDIA's API turns the checked evidence into plain advice: where the candidate is lagging, one-line actions, rewrites of real resume lines and a learning plan. Personal details (name, email, phone, links) are removed before anything is sent. The LLM only sees the evidence ledger, and its reply is checked against it: gaps must be skills the ledger marked missing, and rewrites must start from a real resume line without adding a missing skill. **The score always comes from the ML model.** The feature turns on when the server has an `NVIDIA_API_KEY` environment variable; the key is never stored in the repo. Code: `src/talentlens/assistant/llm.py`, tests in `tests/test_llm.py`.
- **Download report**: a PDF summary of the current analysis, recomputed on the server.
- **Model insights**: test metrics, the model comparison, per-family results and the experiment figures, all read from `reports/`.

The design mockup the UI was built from is in `design/mockup.html`.

### Call it from Python

```python
from talentlens.inference.predict import predict

result = predict(resume_text, job_description_text)   # or predict(pdf_bytes, job_description_text)
result["matching_score"], result["suitability"], result["confidence"]["prediction_set"]
```

`predict()` always returns a JSON-serialisable `dict`. Bad input (empty, too short, gibberish, broken PDF…) returns `{"status": "error", "error": {"code", "message"}}` instead of a score. The full schema is in [docs/05_prediction.md](docs/05_prediction.md).

### REST API

| Method | Path | Body |
|---|---|---|
| POST | `/api/predict` | JSON `{"resume": "...", "job_description": "..."}` |
| POST | `/api/predict_file` | multipart: `file` (PDF or .txt) + `job_description` |
| POST | `/api/ask` | JSON `{"resume", "job_description", "question"}`: grounded assistant answer |
| POST | `/api/rank` | multipart: `files` (up to 25 PDF/.txt resumes) + `job_description`: ranked shortlist |
| POST | `/api/report` | JSON `{"resume", "job_description"}`: PDF report |
| GET | `/api/insights` | model metrics read from `reports/` and `models/` |
| GET | `/api/health`, `/api/examples`, `/api/assistant/suggestions` | |

Interactive API docs: http://localhost:8000/docs

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Deploy

Two free pieces:

- **API on Render.** The repository deploys as one Docker web service (`Dockerfile`), and `render.yaml` sets it up as a free Render service (New → Blueprint → pick this repo). The service also serves the page itself, so https://profiloe.onrender.com works on its own.
- **Front end on Firebase Hosting.** `python deploy/firebase/build.py https://profiloe.onrender.com` copies `ui/` into `deploy/firebase/public` and writes the API address into `static/config.js`. Then `firebase deploy --only hosting` (run in `deploy/firebase`) publishes it to https://profiloe.web.app. The API allows cross-origin calls, so the same page works from either host.

- The server runs MiniLM on **ONNX Runtime** (`TALENTLENS_EMBED_BACKEND=onnx`), not PyTorch. That brings memory from about 600 MB down to about 430 MB, so it fits a free 512 MB instance, and the image needs no PyTorch.
- It's the same model: `deploy/fetch_onnx.py` downloads the official ONNX export of the same MiniLM snapshot used in training. `tests/test_onnx_parity.py` checks the vectors match, and all 49 challenge pairs give identical scores, labels and confidence sets on both backends.
- `deploy/requirements-deploy.txt` lists only what the server needs, pinned to the training versions so `final_model.joblib` loads identically.
- Free instances sleep when idle, so the first request after a pause takes about a minute, and they have a small CPU share, so a prediction is slower than on a laptop.

---

## How it works

```
resume (PDF/text) ─► clean text, un-glue headers, split into sections and chunks
JD (text)         ─► find mandatory / preferred / unfamiliar requirements, years, degree
                         │
            skills (143-skill taxonomy, 450+ aliases) · experience · education · job family
            MiniLM sentence embeddings (semantic fallback with a calibrated threshold)
                         │
              EVIDENCE LEDGER: every requirement -> MATCHED / NOT_FOUND / MISSING_INFO / CONFIRMED_MISMATCH
                         │
              36 pair features (coverage ratios, experience fit, education fit, similarities, field)
                         │
      clip to training range -> Logistic Regression -> sigmoid calibration -> class-weighted decision
                         │
   score + label + probabilities + conformal confidence + exact group-Shapley explanation
```

## Results

Every number below is on data the model never trained on. The dataset is noisy: about 20–25% of labels looked wrong on manual review. So the absolute numbers are modest, and I report them as measured.

| Evaluation | Macro-F1 | Notes |
|---|---|---|
| Always "Unsuitable" / random guess | 0.22 / 0.33–0.35 | lower bounds |
| Keyword matching (TF-IDF) baseline | 0.38 | what a plain ATS keyword matcher does |
| **Test: unseen job descriptions** | **0.474** | ROC-AUC 0.67, calibration error (ECE) 0.046 |
| **Strict: unseen resumes and unseen JDs** | **0.455** | closest to CampusPe's hidden evaluation |
| External dataset (different source) | ROC-AUC 0.58 | weakest result: domain shift (see docs/06) |
| Hand-written challenge set (7 domains) | matching JD ranked first for **7 / 7** resumes | including nurse, teacher and chef, which are rare in training |

Highlights from the experiments:
- **Leakage demo.** A model that only knows *which* resume and JD it's looking at, without reading them, scores 0.62 on a random split and 0.36 on a JD-grouped split. Our real model barely changes between the two, because it isn't memorising.
- **A robustness bug, found and fixed.** The first models learned a resume-length shortcut and called a near-perfect short resume "Unsuitable, high confidence". After removing length features, clipping inputs and re-running everything, that resume scores 66 → Suitable.
- **Behaviour tests.** Removing a required skill never raises the score. Raising the experience requirement never raises it. Changing only the candidate's name moves it by at most 0.2 points.
- **Explanations are faithful.** Exact Shapley values add up perfectly, and the group named as the biggest driver really is the biggest in 99% of cases.

## Documentation

| Module | Document |
|---|---|
| 0 · Plan and architecture | [docs/00_architecture.md](docs/00_architecture.md) |
| 1 · Dataset: sources, licences, cleaning, labels, splits | [docs/01_dataset.md](docs/01_dataset.md) |
| 2 · EDA: 8 findings incl. misleading relationships | [docs/02_eda_findings.md](docs/02_eda_findings.md) · [notebook](notebooks/02_eda.ipynb) |
| 3 · NLP pipeline and features | [docs/03_features.md](docs/03_features.md) |
| 4 · Models, comparison, experiments | [docs/04_models.md](docs/04_models.md) · [experiment log](experiments/log.csv) |
| 5 · Prediction engine, score meaning, input handling | [docs/05_prediction.md](docs/05_prediction.md) |
| 6 · Evaluation and error analysis | [docs/06_error_analysis.md](docs/06_error_analysis.md) |
| 7 · Explainability | [docs/07_explainability.md](docs/07_explainability.md) |
| 8 · Assistant: grounded Q&A about a result | [docs/08_assistant.md](docs/08_assistant.md) |
| 9 · Behaviour and generalisation tests | [docs/09_testing.md](docs/09_testing.md) |
| **Critical-thinking answers (the 6 questions)** | [docs/10_critical_thinking.md](docs/10_critical_thinking.md) |
| Requirements checklist | [docs/CHECKLIST.md](docs/CHECKLIST.md) |

## Reproducing everything from scratch

The data isn't committed (licence, size and personal data). The scripts re-download it at pinned versions.

```powershell
.\scripts\run_module1.ps1     # download, clean, split, label audit          (~3 min)
.\scripts\run_module2.ps1     # EDA figures + executed notebook              (~2 min)
.\scripts\run_module3.ps1     # threshold calibration + features             (~20 min, CPU)
.\scripts\run_module4.ps1     # model comparison, experiments, embeddings    (~30 min)
.\scripts\run_modules5to7.ps1 # conformal, evaluation, explainability, tests (~5 min)
.\.venv\Scripts\python.exe -m talentlens.models.behaviour   # Module 9 challenge set
```

Seeds are fixed (42) and dataset revisions are pinned.

## Project structure

```
configs/config.yaml          seeds, paths, dataset revisions
data/taxonomy/skills.yaml    skill taxonomy (edit to add skills; no code change needed)
data/challenge/pairs.yaml    hand-written challenge set (7 domains)
src/talentlens/
  data/        download, clean, split, label audit, external set
  nlp/         PDF reading, text cleaning, sections, skills, experience, education, requirements, embeddings
  features/    resume/JD profiles, evidence ledger, pair features
  models/      training, experiments, conformal, evaluation, explainability report, behaviour tests
  inference/   predict(), input validation, explanations
  assistant/   grounded Q&A assistant (Module 8)
  api/         FastAPI app
ui/            the Profiloe web front end (HTML/CSS/JS, no build step)
design/        UI mockup and screenshots
models/        final model, calibration files, model card
reports/       figures, metrics (JSON), examples, error cases
experiments/   experiment log + archived earlier runs
tests/         unit, pipeline, prediction, API tests
```

## Assumptions

- The training labels reflect a recruiter-style judgement based only on resume and JD text.
- Requirements a JD doesn't mark as optional are treated as **mandatory**.
- A skill that isn't on the resume is "not demonstrated" (`NOT_FOUND`), never a confirmed mismatch. Resumes list what people have, not what they lack.
- Contact details, names and resume length carry no suitability signal. Contact details are redacted and length isn't a model input.
- English input only.

## Limitations

1. **Noisy, single-source labels.** About 20–25% of labels look wrong, so no model trained on them can be very accurate. The scores are best used as a **ranking and screening signal**, not a hiring decision.
2. **Domain shift.** The model was trained on US tech/finance resumes. On a very different source (the external set) its separation is weak (AUC about 0.58). For real use, recalibrate on a small labelled sample from the target population.
3. **What isn't modelled.** Seniority and management level, the type of each requirement, and "hard stop" requirements are not modelled (see the error analysis). Scanned PDFs (no OCR) and non-English text aren't supported.
4. **Rule-based parsing.** Unusual resume layouts (tables, two columns) parse less well. The semantic skill fallback is tuned for precision (91%), so it misses about two-thirds of unlisted synonyms.

## AI tools usage disclosure

I used an AI coding assistant (Claude) throughout this project:
- to discuss the design,
- to draft code, tests and documentation,
- to help read samples during the label audit.

Every design decision, number and claim was checked by running the code: all results come from the scripts in this repository and are logged in `experiments/log.csv` and `reports/metrics/`. Where the assistant's first version was wrong (several regex bugs, a model that broke on short resumes, an over-lenient semantic threshold, an unfair model comparison), the problem was found through testing, fixed, and documented in the relevant module doc.

I can explain, modify and debug every part of the implementation.

## Data and licences

- **Main dataset:** [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit), no licence stated. Used for research/evaluation only and not redistributed.
- **External test set:** [`netsol/resume-score-details`](https://huggingface.co/datasets/netsol/resume-score-details), Creative Commons.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0).

See [docs/01_dataset.md](docs/01_dataset.md).
