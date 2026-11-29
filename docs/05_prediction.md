# Module 5: the prediction engine

```python
from talentlens.inference.predict import predict

result = predict(resume, job_description)
# resume: plain text (str) or the bytes of a PDF file; job_description: plain text
```

It returns a JSON-serialisable `dict`. Nothing needs retraining or manual changes for new inputs.

- Code: `src/talentlens/inference/predict.py` (engine) and `src/talentlens/inference/validate.py` (input checks).
- Tests: `tests/test_predict.py`.

## What decides what

These parts are kept strictly separate:

| Output | Comes from |
|---|---|
| `suitability`, `matching_score`, `probabilities` | the **trained, calibrated ML model** (Logistic Regression, see Module 4) |
| `confidence` | **conformal prediction** calibrated on out-of-fold predictions for unseen JDs |
| `matched_skills`, `missing_*`, `missing_information`, `confirmed_mismatches`, experience/qualification assessment | the deterministic **evidence ledger** (Module 3), with resume quotes as evidence |
| `contextual_relevance` | MiniLM / TF-IDF similarities (also inputs to the model) |
| `explanation` | built only from the model output and the extracted evidence |

The ledger never overrides the model. If the evidence looks strong but the model is unconvinced (or the other way round), you see both, and the explanation says the model weighs everything together.

## Output schema

| Field | Meaning |
|---|---|
| `status` | `"ok"` or `"error"` (then `error.code` + `error.message`, no score) |
| `matching_score` | 0–100: `100 × (P(Suitable) + 0.5 × P(Partially Suitable))`, the expected suitability on a 0 / 0.5 / 1 scale |
| `suitability` | Suitable / Partially Suitable / Unsuitable = `argmax(P × w)` with class weights tuned on out-of-fold data (Module 4) |
| `score_band` | which band the score falls in, and the label mix actually observed in that band on unseen JDs |
| `probabilities` | calibrated probability of each class |
| `confidence` | `level` (high / medium / low), `prediction_set` (the labels that remain plausible at the target coverage), `top_probability` |
| `matched_skills` | each matched requirement with `match_method` (exact = taxonomy, semantic = embedding ≥ calibrated threshold), the resume line used as evidence, and the JD line it came from |
| `missing_mandatory_requirements` | mandatory skills not found, **plus** experience/education requirements that are not met or can't be checked, each with its status |
| `missing_preferred_skills` | preferred ("nice to have") skills not found |
| `experience_assessment` | required years, candidate years, source (stated vs computed from dates), status, detail |
| `qualification_assessment` | required vs candidate degree level, status, detail |
| `contextual_relevance` | semantic similarities, requirement coverage, keyword similarity, job families |
| `missing_information` | requirements the resume is **silent** on (can't be judged) |
| `confirmed_mismatches` | requirements the resume **contradicts** (e.g. 2 years when 5 are required) |
| `not_evidenced_skills` | all skills asked for but not shown |
| `explanation` | summary + supporting evidence + opposing evidence |
| `warnings` | anything that makes the result less reliable (see below) |
| `meta` | model version, guessed job title, word counts, latency |
| `features` | the 34 model features, for transparency and debugging |

### Missing information vs confirmed mismatch

| Status | When | Example |
|---|---|---|
| `MATCHED` | resume shows the requirement is met | 4 years stated, 3 required |
| `NOT_FOUND` | a required **skill** isn't shown anywhere | JD wants Spark, resume never mentions it |
| `MISSING_INFO` | a measurable requirement the resume is **silent** on | degree required, no education section |
| `CONFIRMED_MISMATCH` | the resume **contradicts** the requirement | 10+ years required, resume says 4 |

A missing skill is reported as `NOT_FOUND`, never as a confirmed mismatch. Resumes list what people have, not what they lack.

## Input handling (`validate.py`)

**Errors** (no score is produced):

| Code | When |
|---|---|
| `EMPTY_RESUME` / `EMPTY_JOB_DESCRIPTION` | nothing provided |
| `INVALID_PDF` | not a PDF, corrupted, password-protected, more than 20 pages, or scanned (no text layer) |
| `RESUME_TOO_SHORT` | fewer than 15 words |
| `JOB_DESCRIPTION_TOO_SHORT` | fewer than 8 words |
| `UNSUPPORTED_LANGUAGE` | under 60% of letters are Latin |
| `UNREADABLE_RESUME` / `UNREADABLE_JOB_DESCRIPTION` | no recognisable resume/job content at all (no skills, dates, education or requirements) **and** few known words |

**Warnings** (a prediction is still made):

| Code | When |
|---|---|
| `SHORT_RESUME`, `SHORT_JOB_DESCRIPTION` | under 80 / 40 words |
| `TRUNCATED` | over 60,000 characters |
| `UNUSUAL_TEXT` | under 70% known words |
| `PDF_TEXT_PARTLY_UNREADABLE` | `/gid00038`-style glyph codes removed |
| `NO_STRUCTURED_CONTENT` | no skills, dates or requirements found |
| `INPUTS_LOOK_SWAPPED`, `RESUME_LOOKS_LIKE_JD`, `JD_LOOKS_LIKE_RESUME` | the inputs look like they're in the wrong boxes |
| `NO_SKILLS_IN_JD` | no specific skills in the job description |
| `CONTRADICTORY_EXPERIENCE` | stated years and employment dates differ by 5+ years |

**Job descriptions that are just a list of skills.** Found during UI testing: a recruiter pasted `data anyasis,machine learning,sql,ai`, and it was rejected as "3 words".
- Words are now counted properly (`sql,ai` = 2 words, not 1).
- A short text that is entirely a comma/semicolon/newline-separated list (≤ 40 words, every item ≤ 5 words) is parsed in **skill-list mode**. Each item becomes a mandatory requirement:
  - exact taxonomy lookup, ignoring case (`ai` → Artificial Intelligence, newly added to the taxonomy);
  - then **typo-tolerant matching** with rapidfuzz (`data anyasis` → Data Analysis, 88% similar; only items of 5+ characters, so `go` can't fuzzy-match `git`);
  - anything else becomes an unfamiliar requirement.
- A `JD_IS_SKILL_LIST` warning says that experience, education and context are then unknown.
- **No training or external JD qualifies for list mode (0 of 350 and 0 of 622)**, so this path can't create train/serve skew. Adding "AI" to the taxonomy does change training features (at least one feature changed in 9.5% of training pairs), so the pipeline was rebuilt and retrained.

Text clean-up before prediction:
- unicode normalisation
- "C o m m i t t e d"-style spaced letters joined back together
- PDF glyph codes removed

**How the checks were tuned on real data** (`reports/metrics/validation_check.txt`):

| Data | Result |
|---|---|
| 800 normal primary pairs | 0 errors; 1 false "looks like a JD" warning |
| 622 valid external pairs | 3 errors, all genuinely empty resumes. 17 false "looks like a JD" warnings (2.7%, from Pakistani-format resumes) |
| Gibberish resumes / JDs | 14 / 15 blocked for each, including fluent nonsense like "Zerbits the clownfish…" |
| JDs pasted into the resume box | 49 / 55 warned |
| Resumes pasted into the JD box | 16 / 57 warned (a weaker signal; documented limitation) |

An earlier version **rejected 21 valid external resumes** as gibberish (ALL CAPS, glued words, broken PDF fonts). That's why "unreadable" now needs *both* no structured content and few known words.

## The robustness bug found here, and the fix

The first end-to-end test used a short, clean resume that matched the job almost perfectly. The model said **Unsuitable, 71%, "high confidence"**. Diagnosis:
- **Two inputs were far outside the training range.** TF-IDF similarity was above the training maximum, because short texts share more words. Resume length was below 99.9% of training resumes.
- **The models had learned a length shortcut.** Changing only `resume_len_log` moved P(Unsuitable) from 0.65 to 0.27. Yet Module 2 had found no relationship between length and label (ρ ≈ 0).

Fixes, applied to every model, after which Module 4 was **fully re-run** (the earlier results are archived in `experiments/archive/`):
1. The length features are no longer model inputs. They're still computed, for reports only.
2. Every pipeline starts with `ClipToTrainRange`: each feature is clipped to the 1st–99th percentile of the training folds.
3. The v2 adoption rule now has a stated log-loss tolerance of 0.02 instead of a post-hoc override.

Result: the same strong-match resume now scores **66.3 → Suitable** (was 23.8 → Unsuitable). A senior role it doesn't qualify for scores 32.2, and an unrelated nursing job 15.8 (`reports/examples/predict_examples.json`).

## What the score means

The score is the calibrated expected suitability. On unseen JDs (out-of-fold), each band contained:

| Score | Meaning | Share of pairs | Unsuitable | Partial | Suitable |
|---|---|---|---|---|---|
| 0–35 | low fit | 48% | **64%** | 18% | 18% |
| 35–50 | borderline | 35% | 42% | 29% | 29% |
| 50–65 | moderate fit | 15% | 30% | 34% | **36%** |
| 65–100 | strong fit signal | 1.6% | 18% | 37% | **44%** |

**Honest reading:** the score is a **ranking signal**, not a guarantee. Higher bands contain clearly more suitable candidates, but even the top band is only 44% Suitable. With 20–25% label noise (Module 1), no score from this data can be much sharper. Its Spearman correlation with the label on test is 0.32.

## Confidence (conformal prediction, `models/conformal.json`)

- **Target:** each prediction set contains the true label at least 80% of the time on new pairs like the calibration pairs.
- **Achieved:** 80.0% out-of-fold and **83.9% on test**. Coverage on unseen JDs is above the target.
- **Set sizes on test:** a single label 27% of the time ("high" confidence), two labels 44% ("medium"), all three 29% ("low").
- **Why 80% and not 90%:** at 90% there were *no* single-label sets at all, so every prediction would have said "unsure". That's honest but useless. 80% keeps a meaningful target and still gives clear answers when the model can give them.
- **Caveat:** the guarantee is on average over many pairs, and it weakens if CampusPe's data differs from this dataset (see the external results in Module 6).

## Speed (`scripts/benchmark_latency.py` → `reports/metrics/latency.json`)

| | Value |
|---|---|
| one-time model load + warm-up | about 17 s (MiniLM + model files) |
| per prediction, real resumes (about 5,600 chars) | **median 1.14 s**, p90 2.5 s |
| per prediction, short resume | about 0.5 s |

Almost all of the time is MiniLM embedding the text chunks on the CPU. The model, the ledger and the explanation together take under 0.1 s. Profiling showed the first version of the explanation code was wasting 0.6 s per call by scoring rows one at a time; it now scores everything in one batch. The API warms the model up at startup, so users never wait the 17 s.

## Tests

`tests/test_predict.py` (19 tests) checks:
- the output schema, and that it is JSON-serialisable
- a strong match outranks an unrelated job by more than 15 points
- matched / missing skills
- missing info vs confirmed mismatch
- unfamiliar skills are reported
- contradictory-experience warning
- every input error code
- PDF input gives the same result as text
- an invalid PDF is rejected
- swapped inputs are detected
- the same input gives the same output
- **changing only the candidate's name doesn't change the score**
- exact explanation additivity

Full suite (including the API tests): see `docs/09_testing.md`.
