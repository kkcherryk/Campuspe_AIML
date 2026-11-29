# Profiloe

**How well does this resume fit this job, and what's the proof?**

[Live demo](https://profiloe.web.app) · [Critical-thinking answers](docs/10_critical_thinking.md) · [Error analysis](docs/06_error_analysis.md) · [Requirements checklist](docs/CHECKLIST.md)

![Profiloe](design/readme.png)

Keyword filters miss people who say the right thing in different words, and they never explain themselves. Profiloe is my attempt at something better. Give it a resume and a job description, and it returns:

- a **score** from 0 to 100 and a **label**: Suitable, Partially Suitable or Unsuitable
- the **evidence**: each requirement it found, whether the resume shows it, and the line that proves it
- **how sure it is**, and what pushed the score up or down
- a short **PDF report** with what's missing and what to do next

A trained machine learning model makes the decision. No LLM is involved in the score.

I built it for the CampusPe AI/ML internship assignment. The Python package is called `talentlens`, the project's first name.

> The demo runs on a free server that goes to sleep. If nobody has used it for a while, the first request can take about a minute.

## Results

All of this is on data the model wasn't trained on.

| Test | Profiloe | Compared with |
|---|---|---|
| New job descriptions (1,599 pairs) | **0.474 macro-F1**, 52.0% accuracy | keyword matching 0.379 · always "Unsuitable" 0.222 |
| New job descriptions *and* new resumes (566 pairs) | **0.455 macro-F1**, 48.2% accuracy | |
| A different dataset (622 pairs) | **0.584 ROC-AUC** | plain TF-IDF does better: 0.623 |
| My own examples, 7 fields | right job ranked first for 7 of 7 resumes | small set, written for this project |

Half the pairs are "Unsuitable", so always guessing that gets about 50% accuracy while never finding a good candidate. That's why I use macro-F1, which counts all three classes equally.

These are modest numbers. I read 30 labels by hand and judged roughly 20–25% of them doubtful, which limits any model trained on this data.

**Three things I learned:**

1. **A random split would have fooled me.** A model that only knew *which* job and resume it was looking at, without reading a word, scored 0.618 on a random split. With new jobs it dropped to 0.362. So I split by job description.
2. **The best score isn't always the best choice.** Gradient Boosting scored a little higher in cross-validation (0.433 vs 0.418), but the gap is inside the noise and it fit its training data perfectly. I chose Logistic Regression because it's simpler, steadier and has better calibrated probabilities.
3. **Test with awkward inputs.** An early model rejected a near-perfect resume just because it was short. Finding out why led me to drop the length features and retrain everything.

## How it works

```
Resume + job description
        │
        ▼
Read and clean the text, find skills, years, degree and field
        │     144-skill dictionary first, MiniLM for meaning
        ▼
Evidence ledger: MATCHED · NOT_FOUND · MISSING_INFO · CONFIRMED_MISMATCH
        │
        ▼
34 features: skills, experience, education, meaning, context
        │
        ▼
Logistic Regression → calibrated probabilities → score and label
        │
        ▼
Confidence set, exact Shapley explanation, PDF report
```

"Not mentioned" and "doesn't meet the requirement" are different things, and the ledger keeps them apart. A resume that doesn't list a degree isn't treated as proof that there isn't one.

## Run it

You need Python 3.10 or newer. I developed it on 3.12 on Windows, CPU only.

```powershell
git clone https://github.com/kkcherryk/Campuspe_AIML.git
cd Campuspe_AIML
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

Start the app, then open http://localhost:8000:

```powershell
.\.venv\Scripts\python.exe -m uvicorn talentlens.api.app:app --port 8000
```

The trained model is already in `models/`. The first run downloads MiniLM (about 80 MB).

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**From Python:**

```python
from talentlens.inference.predict import predict

result = predict(resume_text, job_description_text)   # the resume can also be PDF, DOCX, ODT or RTF bytes
print(result["matching_score"], result["suitability"])
```

Bad input (empty, gibberish, a broken PDF) returns a clear error instead of a score. The full output is described in [docs/05_prediction.md](docs/05_prediction.md), and the API has its own docs at `/docs`.

## What's in the app

| Screen | What it does |
|---|---|
| **Analyze** | Paste text or upload a file (PDF, Word .docx, ODT, RTF, HTML, Markdown or text), and get the score, label, evidence and reasons |
| **Evidence ledger** | Every requirement, its status and the resume line behind it |
| **Ask Profiloe** | Answers questions about the result, such as "Why this score?" It isn't an LLM |
| **Rank candidates** | Up to 25 resumes against one job |
| **History** | Past analyses, saved in your own browser |
| **Model insights** | Metrics, model comparison and charts, weak results included |
| **AI suggestions** | Optional learning tips for missing skills, from an LLM |

**About the AI suggestions.** They need an `NVIDIA_API_KEY` on the server and your permission. Only the names of missing skills from my dictionary are sent, never resume or job text. The tips are general advice and aren't fact-checked, and they can't change the score. My first version, still visible in the Git history, sent resume lines and didn't remove names reliably, so I replaced it.

**About privacy.** There's no database. Uploaded text is processed in memory. Ask Profiloe keeps the last 32 resume and job pairs in memory until the server restarts.

## Rebuild everything

The datasets aren't in the repo because of licensing, size and personal data. The scripts download fixed versions and use seed 42.

```powershell
.\scripts\run_module1.ps1       # data, about 3 min
.\scripts\run_module2.ps1       # analysis and charts, about 2 min
.\scripts\run_module3.ps1       # features, about 20 min
.\scripts\run_module4.ps1       # models and experiments, about 30 min
.\scripts\run_modules5to7.ps1   # evaluation and explanations, about 5 min
.\.venv\Scripts\python.exe -m talentlens.models.behaviour   # behaviour tests
.\.venv\Scripts\python.exe -m talentlens.models.drift       # drift report
```

## Read more

| Topic | Where |
|---|---|
| Architecture | [docs/00](docs/00_architecture.md) |
| Dataset, labels and splits | [docs/01](docs/01_dataset.md) |
| Data analysis, 8 findings | [docs/02](docs/02_eda_findings.md) · [notebook](notebooks/02_eda.ipynb) |
| Text processing and features | [docs/03](docs/03_features.md) |
| Models and experiments | [docs/04](docs/04_models.md) · [log](experiments/log.csv) |
| Prediction and score meaning | [docs/05](docs/05_prediction.md) |
| Evaluation and hard cases | [docs/06](docs/06_error_analysis.md) |
| Explanations | [docs/07](docs/07_explainability.md) |
| Assistant | [docs/08](docs/08_assistant.md) |
| Behaviour tests | [docs/09](docs/09_testing.md) |
| Critical-thinking answers | [docs/10](docs/10_critical_thinking.md) |

<details>
<summary><b>Folder structure</b></summary>

```
configs/       seeds, paths, dataset versions
data/          skill dictionary and my own test examples
src/talentlens/
  data/        download, clean, split
  eda/         data analysis
  nlp/         PDF reading, skills, experience, education, embeddings
  features/    evidence ledger and the 34 features
  models/      training, evaluation, experiments, drift
  inference/   predict(), input checks, explanations
  assistant/   Ask Profiloe and the AI suggestions
  api/         FastAPI server, PDF report, metrics
ui/            web page (plain HTML, CSS and JavaScript)
models/        trained model and model card
reports/       results and charts
experiments/   experiment log
deploy/        hosting files
tests/         automated tests
```

</details>

<details>
<summary><b>Deployment</b></summary>

- **API:** the `Dockerfile` runs on Render's free plan (`render.yaml`). It uses ONNX Runtime instead of PyTorch to fit in 512 MB, and tests check that both give the same vectors.
- **Page:** Firebase Hosting. Build it with `python deploy/firebase/build.py https://profiloe.onrender.com`, then run `firebase deploy --only hosting` inside `deploy/firebase`.
- **Monitoring:** `/metrics` exposes request counts and timings in Prometheus format. No alerting is set up.

</details>

## Assumptions

- The labels reflect a judgement made only from the resume and job text.
- A requirement is mandatory unless the job says it's optional.
- A skill that isn't on the resume is "not found", never proof that the person lacks it.
- Names, contact details and resume length shouldn't affect the result.
- Text is in English.

## Limitations

- **Noisy labels from one source.** Use the score to sort and screen, with a person deciding. "Suitable" is the weakest class: it finds only 31% of them.
- **It doesn't travel well yet.** On the other dataset it does worse than simple word overlap. 29 of the 34 features look very different there, which may be part of the reason. I'd recalibrate on real local data first.
- **The score and label can seem to disagree.** They use different formulas, so a score of 45 can be labelled Suitable.
- **Seniority isn't modelled,** and neither are strict must-haves.
- **Parsing is rule-based.** Two-column layouts and tables are harder, scanned PDFs, images and old .doc files aren't supported, and a job ad that lists only duties may give it no skills to check.
- **Fairness isn't proven.** Changing only the name moved the score by at most 0.2 points in 35 tests. That's a good sign, but a small test.

## AI tools I used

I used Claude, an AI coding assistant, throughout: to discuss the design, to draft code, tests and documentation, and to help read samples in the label audit.

The reported results come from running the scripts in this repository, and the runs are logged in `experiments/log.csv` and `reports/metrics/`. Some of its first versions were wrong: broken regexes, a model that failed on short resumes, a threshold that was too lenient, an unfair model comparison and an unsafe AI feature. Testing exposed these, and they were fixed.

## Data and licences

- Training: [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit). No licence is stated, so I use it only for this assignment and don't redistribute it.
- External test: [resume-score-details](https://huggingface.co/datasets/netsol/resume-score-details), Creative Commons.
- Embeddings: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0.
