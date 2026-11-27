# TalentLens AI: architecture and plan

These are my design notes, written before any code. The deadline is 29 Nov 2026, 6 PM IST, so the plan is time-boxed.

## How I see the problem

We get two blocks of text, a resume and a job description, and have to say how well they fit.

The first thing I noticed is that this isn't really "classify the resume". The same resume can be a great fit for one job and a bad fit for another. The label belongs to the pair, not to either document. So the model should learn from features that describe the pair. Examples:

- what fraction of the job's required skills show up in the resume
- the gap between the years the job asks for and the years the candidate has
- whether the education level meets the requirement
- how close the two texts are in meaning

There's a nice side effect. A feature like "60% of required skills covered" means the same thing for a nurse job as for a Python job. That is what should let the model work on job roles it never saw in training.

It also means I have to be careful with splitting. If the same job description is in both train and test, the model can just remember it, and the test score will look better than it should. I expect this to be the trap behind CampusPe's "98% accuracy" question.

CampusPe will test on their own hidden data, so I'm prioritising reliability on unseen inputs over squeezing out the last bit of accuracy.

## What the assignment requires

| Area | What they ask | Where I handle it |
|---|---|---|
| Data | find or build a dataset, document sources, labels, licences, biases, quality issues | Module 1, `docs/01_dataset.md` |
| EDA | statistical analysis, at least 5 findings with charts | Module 2 |
| Features | process raw resumes/JDs, handle missing and unfamiliar info, avoid leakage | Module 3 |
| Models | a baseline plus at least 3 models, tuning, experiment log, justified choice | Module 4 |
| Evaluation | metrics beyond accuracy, over/underfitting, 5+ error cases, slices by category | Module 6 |
| Output | `predict(resume, job_description)` returning score, label, matched skills, missing requirements, experience and education checks, explanation | Module 5 |
| Missing vs mismatch | tell "resume doesn't say" apart from "resume says no" | evidence ledger (below) |
| UI | basic UI with PDF upload or text entry | UI step |
| Write-up | 6 critical-thinking answers, README with setup, limitations, AI usage | Module 10 |

One conflict: my original brief said to skip the UI, but CampusPe's PDF says a basic UI is mandatory. So I'm building one, a small, animated page on top of a proper API, but only after the ML parts are solid.

## Architecture

```
TRAINING
  public data -> clean -> label audit -> grouped split (by job / resume)
             -> feature extraction (same code used at prediction time)
             -> models: baseline, Logistic Regression, SVM, Random Forest, Gradient Boosting
             -> pick best on validation -> calibrate probabilities -> save model

PREDICTION
  resume (PDF or text) + job description
    -> extract and clean text
    -> parse skills, experience, education, requirements
    -> evidence ledger + semantic similarity + feature vector
    -> trained model -> score, label, confidence, explanation
    -> FastAPI -> web UI
```

### The pieces

- **Parsing.** Turns raw text into facts: skills, years of experience, degree, which requirements are mandatory or preferred. This part is deterministic, so it's easy to unit-test.
- **Evidence ledger.** Goes through the job's requirements one at a time and marks each one:
  - `MATCHED`: the resume shows it. Example: the job wants 3+ years of Python and the resume says 4 years.
  - `CONFIRMED_MISMATCH`: the resume shows the opposite. Example: the job wants 5+ years and the resume says 2.
  - `MISSING_INFO`: the resume doesn't mention it, so we can't judge. Example: a degree is required but there's no education section.

  The assignment explicitly asks for this distinction. It matters because a resume without an education section isn't proof the person has no degree.
- **Semantic layer.** A small sentence-embedding model (MiniLM) that catches synonyms and skills my skill list doesn't know, like "built REST services" vs "API development".
- **ML model.** Learns how much each piece of evidence should count. This is the actual machine learning: the weights come from data, not from me picking them.
- **Calibration.** Makes the probabilities honest. If the model says 70%, it should be right about 70% of the time.
- **Explanation.** Uses the model's feature contributions (SHAP) plus the ledger evidence, so every explanation points to something real in the resume.

### Features (around 30 in total)

1. **Skill coverage.** Share of mandatory and preferred skills found, both exact and semantic matches; counts; overlap.
2. **Experience.** Years required, years stated, the gap, a "not stated" flag, seniority match.
3. **Education.** Required level vs candidate level, field relevance, a "not stated" flag.
4. **Context.** Embedding similarity of the full texts, of the experience section vs the responsibilities, and of job titles.
5. **Document quality.** Length, sections found, how confident the parser was.

Things I'm deliberately leaving out: raw word counts from a single document, names, locations, gender cues. They either let the model memorise or add bias.

### How the score works

The model gives three probabilities that add to 1. I turn them into a 0 to 100 score as:

```
score = 100 x ( P(Suitable) + 0.5 x P(Partially Suitable) )
```

The label is whichever class has the highest probability. If the model can't separate two classes with confidence, I'll say so instead of pretending. The requirement checks are shown next to the model's answer, never mixed in secretly.

## Tools

| Tool | Why I picked it |
|---|---|
| scikit-learn | Fast on CPU, interpretable models, good cross-validation tools. There's no GPU on my laptop, so fine-tuning big models isn't realistic. |
| sentence-transformers (all-MiniLM-L6-v2) | Small (80 MB), runs on CPU, good at semantic similarity, Apache-2.0 licence |
| spaCy + regex | Sentence splitting and pattern matching for years and dates |
| PyMuPDF | Reliable PDF text extraction |
| rapidfuzz | Typo-tolerant matching ("Tensorflow" vs "TensorFlow 2") |
| SHAP | Per-prediction explanations that come from the real model |
| FastAPI + plain HTML/CSS/JS | A custom animated UI without a build step, and an API I can test |
| pytest | Unit and behaviour tests |

My setup: Python 3.12, git, no GPU, 17 GB free.

## Folder layout

```
configs/      settings, seeds, paths
data/         raw and processed data (not committed, the scripts rebuild it)
docs/         write-ups for each module
notebooks/    EDA
src/talentlens/
  data/       download, clean, split, label audit
  nlp/        PDF reading, cleaning, skills, education, experience, requirements, embeddings
  features/   pair features
  models/     training, evaluation, calibration
  inference/  predict(), ledger, scoring, explanations
  assistant/  optional Q&A helper (never changes predictions)
  api/        FastAPI app
ui/           the web page
models/       saved model + model card
experiments/  experiment log
reports/      figures and metrics
scripts/      one-command runners
tests/
```

## Dataset plan

CampusPe doesn't give data, so the labels are the hardest part.

1. **Main data.** A public Hugging Face dataset with about 8,000 resume–job pairs labelled No Fit, Potential Fit and Good Fit. These map straight onto Unsuitable, Partially Suitable and Suitable.
2. **External test set.** A second dataset from a different source. I never train on it; it's only used to check generalization.
3. **Skill list.** Based on public taxonomies (O*NET / ESCO) plus my own aliases.
4. **Challenge set.** Around 50 pairs I edit by hand: remove a required skill, lower the experience, drop the education section, and so on. Each edit has a known effect on the right answer, so these test whether the model reacts in the right direction. They're never used for training.

I won't edit or invent labels to push accuracy up. I'll audit them and report what I find.

## What should make this stand out

- Pair features, with a clear reason why they generalize.
- A measured comparison of a random split vs a grouped split, showing how leakage inflates scores.
- The three-state evidence ledger.
- Calibrated confidence, and saying "not sure" when the model isn't sure.
- Behaviour tests. Removing a required skill should never raise the score. Changing only the candidate's name shouldn't change anything.
- An experiment log, so every number can be traced.
- An animated UI that's actually backed by the model.

## Timeline

| Step | Content | Budget |
|---|---|---|
| 0 | this plan | done |
| 1 | data: download, clean, split, audit | 3 h |
| 2 | EDA and findings | 2.5 h |
| 3 | NLP and features, unit tests | 5 h |
| 4 | models, tuning, log, calibration | 4 h |
| 5 | `predict()` and edge cases | 2.5 h |
| 6 | evaluation and error analysis | 2.5 h |
| 7 | explanations | 1.5 h |
| 9 | behaviour and generalization tests | 2 h |
| UI | API and animated page | 3 h |
| 8 | optional assistant | 2 h |
| 10 | README, critical thinking, final push | 3 h |

If I run short, the assistant goes first.

## Risks I'm watching

| Risk | What I'll do |
|---|---|
| Dataset has no licence or the labels are too noisy | check early, document it, keep a fallback plan |
| Noisy labels cap accuracy | report honestly, calibrate, study the errors |
| Leakage from reused documents | grouped splits, dedup, and a measured experiment |
| Skill extraction misses synonyms | aliases + fuzzy matching + embeddings, with tests |
| Job ad doesn't say what's mandatory | treat unmarked requirements as mandatory, and say so |
| Scanned PDFs with no text | detect them and return a clear error (no OCR) |
| CPU-only, slow predictions | small model, caching, measure the latency |
| Dataset skewed toward tech jobs | report results per category |
| Tight deadline | time boxes, commit after every module |
