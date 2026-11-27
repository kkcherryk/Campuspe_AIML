# Module 0 — TalentLens AI: Architecture & Plan

> Status: **design only, no code yet.** Waiting for approval before Module 1.
> Deadline: **29 Nov 2026, 18:00 IST** (about 45 working hours from the start of this plan).

---

## 1. Understanding of the problem

We have two pieces of unstructured text: a **resume** and a **job description (JD)**. We need to predict how well they fit.

This is **not** a document-classification problem ("is this a Data Science resume?"). It is a **pair-matching problem**: the same resume can be *Suitable* for one JD and *Unsuitable* for another. So the model must learn from **features of the (resume, JD) pair**, such as how much of the JD's mandatory skill set the resume covers and whether the candidate meets the experience requirement. It should not learn from the words of either document alone.

That one decision drives everything else:

- It is the reason the model can **generalize to unseen job roles**. A feature like "fraction of mandatory skills covered = 0.4" means the same thing for a nurse JD as for a Python JD.
- It is the reason we must **split data by JD/resume groups**. If the same JD appears in train and test, the model can memorise the JD and look much better than it really is. That inflated score is exactly the trap behind CampusPe's "98% accuracy" question.

What CampusPe will actually test is hidden data and unseen scenarios: reliability, consistency, generalization and efficiency. So **robustness beats raw accuracy**.

---

## 2. Mandatory requirements checklist

Legend: ☐ = to do. This list is copied into `docs/CHECKLIST.md` and ticked as we go.

| # | Requirement (from the PDF) | Where it is satisfied |
|---|---|---|
| A1 | Source / generate dataset ourselves | Module 1 |
| A2 | Document sources, licences, ground-truth labels | `docs/01_dataset.md` |
| A3 | Assumptions, limitations, biases | `docs/01_dataset.md` |
| A4 | Find and fix data-quality issues | `src/talentlens/data/clean.py` |
| B1 | EDA and statistical analysis | `notebooks/02_eda.ipynb` |
| B2 | Patterns, correlations, anomalies, misleading relationships | `docs/02_eda_findings.md` |
| B3 | **≥ 5 findings** with visualizations | `reports/figures/` |
| C1 | Process unstructured resumes and JDs | `src/talentlens/nlp/` |
| C2 | Extract and engineer features | `src/talentlens/features/` |
| C3 | Handle missing, inconsistent and unfamiliar info | NLP + three-state evidence ledger |
| C4 | Prevent data leakage and justify features | Group split + `docs/03_features.md` |
| D1 | Baseline + **≥ 3 models** compared | Dummy, LR, SVM, RF, (+ gradient boosting) |
| D2 | Train, validate, optimize, document experiments | `experiments/log.csv` + `docs/04_models.md` |
| D3 | Real ML, not rules or an LLM wrapper | Final label and score come from the trained model |
| E1 | Metrics beyond accuracy | Macro-F1, per-class P/R, confusion matrix, ROC-AUC, Brier/ECE |
| E2 | Overfitting / underfitting / generalization | Learning curves, train-vs-val gap, unseen-JD split |
| E3 | **≥ 5 wrong or hard cases** analysed | `docs/06_error_analysis.md` |
| E4 | Performance by profile / job category | Sliced metrics |
| E5 | Measurable improvement recommendations | `docs/06_error_analysis.md` |
| O1 | Input: resume and JD as plain text | `predict()` |
| O2 | Score 0–100, 3-class suitability | `predict()` |
| O3 | Matched skills, missing mandatory requirements | Evidence ledger |
| O4 | Experience and qualification assessment | Evidence ledger |
| O5 | Prediction explanation | `explain.py` |
| O6 | Document what the score means | `docs/05_scoring.md` |
| O7 | **Missing info vs confirmed mismatch** | Three-state ledger (see §3.3) |
| O8 | `predict(resume, job_description)` → JSON-serializable dict | `src/talentlens/inference/predict.py` |
| U1 | **Basic UI**: PDF upload or text entry, JD entry, show all outputs | `ui/` + `api/` |
| T1 | 6 critical-thinking answers backed by evidence | `docs/08_critical_thinking.md` |
| G1 | Python, no paid API, reproducible | `requirements.txt`, fixed seeds, `make`-style scripts |
| G2 | AI-tool usage disclosed | README |
| S1 | One GitHub repo with all artifacts | Repo root |
| S2 | README: setup, UI run steps, dependencies, assumptions, limitations, AI disclosure | `README.md` |
| X1 | Works on unseen inputs with no retraining | Pair features + fixed artifacts |

**One conflict to flag:** the master prompt says "do not build a UI", but the **PDF makes a basic UI mandatory** (§3), and you also asked for smooth animations. Plan: the ML work comes first, then a lightweight animated UI in a fixed time-box of about 3 hours (§9).

---

## 3. Proposed AI/ML architecture

```
                ┌──────────────── OFFLINE (training) ────────────────┐
 public data ─► clean ─► label audit ─► GROUP split (by JD / resume)
                                         │
                       NLP feature extraction (same code as online)
                                         │
                 pair feature matrix  ──►  models: Dummy │ LR │ SVM │ RF │ HGB
                                         │        (CV + tuning, experiment log)
                          select ─► calibrate (isotonic) ─► conformal thresholds
                                         │
                                  models/*.joblib  +  model_card.json
                └────────────────────────────────────────────────────┘

                ┌──────────────── ONLINE (predict) ──────────────────┐
 resume (PDF/text) ─► extract text ─► clean ─► parse:
 JD (text)         ─►                skills · education · experience · requirements
                                         │
            ┌────────────────────────────┼─────────────────────────────┐
     Evidence Ledger              Semantic layer                  Feature vector
 (requirement-by-requirement:   (MiniLM sentence embeddings:   (≈ 30 pair features)
  MATCHED / MISSING_INFO /      fuzzy skill match, section                │
  CONFIRMED_MISMATCH)           similarity)                     calibrated ML model
            └────────────────────────────┼─────────────────────────────┘
                                         ▼
     score 0-100 · label · confidence · prediction set · explanation (SHAP / coef.)
                                         │
                       FastAPI ─► animated web UI   ·   grounded assistant (optional)
```

### 3.1 Layers and responsibilities

| Layer | What it does | Why it is separate |
|---|---|---|
| **Parsing (NLP)** | Turns raw text into structured facts: skills, years, degrees, sections | Can be unit-tested deterministically. Errors show up here first. |
| **Evidence ledger** | Checks each JD requirement against the resume and gives it a state | Makes the output auditable. Satisfies "missing vs mismatch". |
| **Semantic layer** | Embedding similarity for skills and sections the taxonomy doesn't know | Handles unseen skills and synonyms ("built REST services" ≈ "API development"). |
| **ML model** | Learns how to *weigh* the evidence into a suitability label | This is the genuine ML part. Weights come from data, not hand-tuning. |
| **Calibration + conformal** | Turns model output into honest probabilities and an uncertainty set | "Confidence where statistically justified" is an explicit requirement. |
| **Explanation** | Per-prediction feature contributions + ledger evidence | Explanations cite real extracted evidence. Nothing is invented. |

### 3.2 Feature groups (pair features, ~30 in total)

1. **Skill coverage**: mandatory-skill coverage (exact + normalized), preferred-skill coverage, semantic coverage (best embedding match per JD skill), count of JD skills, count of resume skills, Jaccard overlap.
2. **Experience**: years required, years stated, gap (stated − required), `experience_missing` flag, seniority match (intern/junior/senior keywords).
3. **Education**: required level (0–5 ordinal), candidate level, gap, field relevance (embedding similarity of degree field to JD), `education_missing` flag.
4. **Contextual relevance**: cosine similarity of whole resume vs whole JD, of resume experience section vs JD responsibilities, and of job title vs candidate's recent titles.
5. **Document quality**: resume length, number of sections found, parse confidence. These let the model learn to distrust thin or garbled resumes.

*Deliberately excluded:* raw TF-IDF of the resume alone, names, gender cues and location. Single-document text features cause leakage and memorisation, and they add bias risk.

### 3.3 Three-state evidence ledger (the "missing vs mismatch" requirement)

| State | Meaning | Example |
|---|---|---|
| `MATCHED` | Resume provides evidence that meets the requirement | JD: "3+ yrs Python"; resume: "4 years Python" |
| `CONFIRMED_MISMATCH` | Resume provides evidence that **contradicts** the requirement | JD: "5+ yrs"; resume: "2 years of experience" |
| `MISSING_INFO` | Resume is silent, so it **cannot be judged** | JD: "Bachelor's required"; no education section |

These states also feed the model as features (`n_confirmed_mismatch`, `n_missing_info`). The model therefore learns that silence is not the same as failure.

### 3.4 How the score is produced (it comes from the ML model, not rules)

- The model outputs calibrated probabilities `P(Unsuitable), P(Partial), P(Suitable)`.
- **Score = 100 × (P(Suitable) + 0.5 × P(Partial))**: the expected suitability on a 0–1 ordinal scale.
- **Label** = the class with the highest calibrated probability.
- **Confidence** = the top probability. **Conformal prediction set**: if the set contains two classes, we say "uncertain between X and Y". We don't fake certainty.
- Requirement checks are shown **next to** the ML result, never silently mixed into it. The score ranges and their meanings are documented in Module 5.

---

## 4. Technology justification

| Choice | Why | Alternative rejected |
|---|---|---|
| **scikit-learn** (LR, SVM, RF, HistGradientBoosting) | Fast on CPU, interpretable, standard CV and tuning tools | Deep fine-tuning: no GPU, 2-day window, small data, overfitting risk |
| **sentence-transformers `all-MiniLM-L6-v2`** | 80 MB, runs on CPU in milliseconds, strong semantic similarity, Apache-2.0 | Large LLMs: slow, not needed, risk of an "LLM wrapper" verdict |
| **spaCy (`en_core_web_sm`)** + regex | Sentence segmentation, noun chunks, robust date/years patterns | Pure regex: brittle |
| **PyMuPDF** | Fast, accurate PDF text extraction | pdfminer: slower |
| **rapidfuzz** | Typo-tolerant string matching ("Tensorflow" vs "TensorFlow 2") | — |
| **SHAP** (TreeExplainer / LinearExplainer) | Per-prediction feature attributions that reflect the real model | LIME: less stable |
| **FastAPI + vanilla HTML/CSS/JS** | Lets us build a custom animated UI with no build step; API is reusable and testable | Streamlit: quick, but limited animation control and looks like every other submission |
| **pytest** | Unit tests and behavioural tests | — |

**Environment observed:** Python 3.12.0, git 2.53 (user `K Karthik` already configured), **no GPU** (CPU-only design), 17 GB free on D:. GitHub CLI is not installed, so pushing will use plain `git` to a repo URL you create.

---

## 5. Folder structure

```
D:\Campuspe_AIML\                 (repo root)
├── README.md
├── requirements.txt
├── configs/config.yaml          # paths, seeds, thresholds, model params
├── data/
│   ├── raw/                     # downloaded as-is (git-ignored if large; script re-downloads)
│   ├── processed/               # cleaned + labelled pairs, splits
│   ├── taxonomy/skills.yaml     # canonical skills + aliases (ML ↔ machine learning ...)
│   └── challenge/               # hand-written stress-test pairs (never used in training)
├── docs/
│   ├── 00_architecture.md  01_dataset.md  02_eda_findings.md  03_features.md
│   ├── 04_models.md  05_scoring.md  06_error_analysis.md  07_assistant.md
│   ├── 08_critical_thinking.md  CHECKLIST.md
├── notebooks/02_eda.ipynb
├── src/talentlens/
│   ├── config.py
│   ├── data/      download.py  clean.py  label_audit.py  split.py
│   ├── nlp/       pdf_reader.py  text_clean.py  taxonomy.py  skills.py
│   │              education.py  experience.py  requirements.py  semantic.py
│   ├── features/  pair_features.py  build_dataset.py
│   ├── models/    train.py  evaluate.py  calibrate.py
│   ├── inference/ predict.py  ledger.py  scoring.py  explain.py
│   ├── assistant/ assistant.py           # optional, never changes predictions
│   └── api/       app.py                 # FastAPI: /predict, /predict_pdf, /ask
├── ui/            index.html  styles.css  app.js     # animated basic UI
├── models/        final_model.joblib  model_card.json
├── experiments/   log.csv  runs/
├── reports/       figures/  metrics/
├── scripts/       run_all.ps1  (download → clean → features → train → evaluate)
└── tests/         test_nlp.py  test_ledger.py  test_predict.py  test_behavioural.py
```

---

## 6. Data flow (one prediction)

1. **Input**: resume (PDF bytes or text) and JD text. Inputs are validated first: empty, too short, non-English or unreadable PDF all return a structured error. We never crash.
2. **Text extraction & cleaning**: PyMuPDF → Unicode normalisation → bullet/whitespace cleanup → section detection (Skills, Experience, Education…).
3. **Parsing**:
   - Skills: taxonomy alias match → fuzzy match → embedding match for unknown phrases.
   - JD requirements: sentence-level cues (`must`, `required`, `minimum` → mandatory; `nice to have`, `preferred`, `plus` → preferred).
   - Experience: years from explicit statements ("5+ years") and date ranges (2019–2023).
   - Education: degree level and field.
4. **Evidence ledger**: each requirement gets MATCHED / CONFIRMED_MISMATCH / MISSING_INFO, with the resume snippet as evidence.
5. **Feature vector**: the exact same function as in training. This prevents train/serve skew.
6. **Model**: calibrated probabilities → score, label, confidence, conformal set.
7. **Explanation**: top SHAP contributions translated into sentences, plus ledger evidence.
8. **Output**: JSON dict. The UI and the assistant only *read* this dict.

---

## 7. Dataset strategy

CampusPe gives no data, so labels are the hardest and most important part. The plan has three tiers:

| Tier | Source (to be verified in Module 1, including licence) | Role |
|---|---|---|
| **1. Real labelled pairs** | Hugging Face `cnamuangtoun/resume-job-description-fit`: resume text + JD text + label {No Fit, Potential Fit, Good Fit}, about 8k pairs. These classes map directly to Unsuitable / Partial / Suitable. | Main training and evaluation set |
| **2. Supplementary real data** | Kaggle resume datasets (e.g. 24-category resume corpus), public JD datasets | Cross-domain checks, EDA, taxonomy coverage |
| **3. Skill taxonomy** | O\*NET technology skills (CC BY 4.0) and/or ESCO skills + hand-curated aliases | Skill normalisation, unseen-skill handling |
| **4. Challenge set** | ~40–60 hand-written pairs built by controlled edits (remove a mandatory skill, lower years, remove education section…) | **Testing only**, never training. Checks the model reacts in the right direction. |

**Labelling principles (no random labels):**
- Tier-1 labels are taken as given, then **audited**: we sample them, check agreement with an independent weak signal (requirement coverage), and document noise. We do not "fix" labels to raise accuracy.
- Synthetic labels exist only in the challenge set, where the correct direction is known by construction (e.g. removing a mandatory skill must not *increase* the score).
- **Leakage controls**: deduplicate near-identical texts; `GroupKFold` / group split so a JD (and a resume) never appears in both train and test. We will report random-split vs group-split accuracy side by side to show how much leakage inflates scores. That comparison is direct evidence for critical-thinking Q1.
- Class imbalance: stratified group splits, `class_weight="balanced"`, and macro-F1 as the main metric.

**Honest expectation:** public resume-fit labels are noisy. Published baselines on this kind of data are often only 60–75% accurate. We will report the real numbers and explain them rather than chase a fake 98%.

---

## 8. What makes this submission stand out

Many candidates will submit "TF-IDF + cosine similarity + Streamlit". These are the differentiators we will build and be able to defend in the interview:

1. **Pair-feature design**, which explains *why* it generalizes to unseen roles.
2. **Leakage experiment**: random split vs group split, measured and shown.
3. **Three-state evidence ledger** (matched / confirmed mismatch / missing info), with evidence snippets.
4. **Calibrated probabilities + conformal prediction sets**: the system says "I'm not sure" when it shouldn't be sure.
5. **Behavioural (CheckList-style) tests**: monotonicity, invariance (changing the candidate's name must not change the score) and robustness (typos, formatting). These count as real reliability evidence.
6. **Model card + experiment log**: every number in the docs is traceable to a run.
7. **Animated UI**: an animated score dial, an evidence ledger that reveals row by row, and skill chips that fly into matched/missing groups. The UI is built in plain CSS/JS on top of a real API.

---

## 9. Development roadmap (time-boxed)

| Module | Content | Time box | Git commit |
|---|---|---|---|
| 0 | Architecture (this doc) | done | `docs: module 0 architecture` |
| 1 | Download, clean, dedupe, label audit, group split, dataset doc | 3 h | ✔ |
| 2 | EDA notebook, ≥5 findings, figures | 2.5 h | ✔ |
| 3 | Taxonomy, parsers, semantic layer, ledger, unit tests | 5 h | ✔ |
| 4 | Feature matrix, 5 models, CV, tuning, experiment log, calibration | 4 h | ✔ |
| 5 | `predict()`, scoring doc, edge-case handling | 2.5 h | ✔ |
| 6 | Evaluation, confusion matrices, slices, ≥5 error cases | 2.5 h | ✔ |
| 7 | SHAP explanations | 1.5 h | ✔ |
| 9 | Behavioural and generalization tests (moved before the UI on purpose) | 2 h | ✔ |
| UI | FastAPI + animated UI (required by the PDF) | 3 h | ✔ |
| 8 | Grounded assistant (optional, only if time allows) | 2 h | ✔ |
| 10 | README, critical thinking, limitations, final push | 3 h | ✔ |

About 31 hours of work, leaving a buffer before the 29 Nov 18:00 deadline. **Cut-line if time runs short:** drop Module 8 first, then conformal prediction (keep calibration).

---

## 10. Technical risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Tier-1 dataset unavailable, licence unclear or too noisy | Core of the project | Verify first in Module 1. Fallback: Kaggle resumes × scraped/public JDs, labelled with a documented weak-supervision scheme audited on a hand-labelled sample |
| Label noise caps accuracy | Lower metrics | Report honestly, measure noise, use calibration, analyse errors |
| Leakage from repeated JDs/resumes | Fake high scores | Group split + dedup + explicit experiment |
| Skill extraction misses synonyms | Wrong "missing skill" lists | Taxonomy aliases + fuzzy + embeddings, plus unit tests on variants |
| Mandatory vs preferred cues absent in JD | Ledger can't separate them | Default to "required" when unmarked, document it, flag low parse confidence |
| Scanned/image PDFs | No text extracted | Detect it and return a clear error (OCR is out of scope; noted as a limitation) |
| Model download needs internet (MiniLM, spaCy) | First run fails offline | Download script + cache; document it |
| CPU-only latency | Slow UI | MiniLM + embedding cache; target < 1.5 s per prediction (will be measured) |
| Domain skew (dataset mostly tech roles) | Poor on non-tech JDs | Slice metrics by category, report it, rely on domain-agnostic pair features |
| 2-day deadline | Incomplete submission | Time boxes + cut-line above; commit after each module |

---

## 11. What you should be able to explain in the interview (Module 0)

- **Why pair features?** The label belongs to the *pair*, not to either document. Pair features transfer across job domains.
- **Why group split?** The same JD in train and test lets the model memorise it, so test accuracy is overstated.
- **Why calibration?** A raw 0.9 from a random forest is not "90% likely". Calibration makes the 0–100 score meaningful.
- **Why three ledger states?** A missing degree line is not evidence the candidate has no degree. Treating it that way would wrongly reject people.
- **Where is the ML?** The model learns the *weights* that combine coverage, experience, education and semantic relevance. We don't hand-pick them.
