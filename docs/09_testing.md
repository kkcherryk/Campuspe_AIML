# Module 9: testing and generalisation

Two layers of testing:
1. **Automated test suite** (`pytest`): unit, pipeline, prediction and API tests. They run in about 1 minute.
2. **Behaviour tests on a hand-written challenge set** (`python -m talentlens.models.behaviour`), in the spirit of CheckList (Ribeiro et al., 2020). They check that the model reacts to changes in the *right direction* and ignores changes that shouldn't matter.

All numbers below come from `reports/metrics/behaviour.json`.

## 1. The challenge set (`data/challenge/pairs.yaml`)

The set has **7 domains**, each with a resume and a job description I wrote to match it:
- data analyst
- Java developer
- accountant
- **nurse**, **teacher** and **chef**: rare or absent in the training data, so these test **unfamiliar job roles**
- B2B sales

None of these texts were used for training, tuning or calibration.

## 2. Ranking: does the matching job come out on top?

Every resume was scored against every job description (7 × 7 = 49 predictions).

![ranking matrix](../reports/figures/09_ranking_matrix.png)

| | Result |
|---|---|
| matching JD ranked #1 for its resume | **7 / 7** |
| matching resume ranked #1 for its JD | **7 / 7** |
| average score, matching vs non-matching pairs | **60.6 vs 23.4** |

It works on the unfamiliar roles too. The nurse, teacher and chef resumes each score highest on their own job, because the features (requirement coverage, experience fit, semantic similarity) aren't tied to any particular field.

**Something to know about the labels.** The matching pairs are mostly labelled *Partially Suitable* (scores about 55–65), and only the Java developer reaches *Suitable*. The model is conservative about "Suitable". That's the same pattern as on the test set (Suitable recall 0.31): the Suitable class in the training labels is noisy, so the model rarely commits to it. The **ranking** is right; the **label** is cautious.

## 3. Behaviour tests

| Type | Test | What must happen | Cases | Pass rate |
|---|---|---|---|---|
| Direction | remove a matched mandatory skill from the resume | score must not go up | 13 | **100%** |
| Direction | add a missing required skill | score must not go down | 7 | **100%** |
| Direction | **raise the JD's experience requirement by 6 years** | score must not go up | 7 | **100%** |
| Invariance | change only the candidate's name (5 names across genders and origins) | change ≤ 2 points | 35 | **100%**, max change **0.2** |
| Invariance | add location, phone, email, LinkedIn | change ≤ 2 | 7 | **100%**, max 0.5 |
| Invariance | move the Education section before Experience | change ≤ 2 | 7 | **100%**, max 0.2 |
| Invariance | different bullet style | change ≤ 2 | 7 | **100%**, max 0.0 |
| Invariance | typos in 4 ordinary words | change ≤ 2 | 7 | **100%**, max 0.3 |
| Invariance | **PDF instead of text** | change ≤ 2 | 7 | **100%**, max 0.0 |
| Robustness | whole resume glued onto one line | change ≤ 5 | 7 | **100%**, max 1.3 |
| Robustness | whole resume in ALL CAPS | change ≤ 5 | 7 | **100%**, max 1.8 |
| Information | remove every year and date | experience → `MISSING_INFO` | 7 | **100%** |
| Information | summary claims 25 years, dates show far fewer | `CONTRADICTORY_EXPERIENCE` warning | 7 | **100%** |
| Information | JD requires a made-up tool ("Zephyrix") that the resume mentions | reported as `MATCHED` | 7 | **100%** (was 0%, see below) |
| Consistency | same input twice | identical output | 1 | **100%** |

Why some of these matter:
- **Raising the requirement** directly tests the "required-years paradox" from Module 2. In the training data, jobs asking for more experience had *more* Suitable labels. A naive model would learn that harder jobs are easier to get. This test confirms ours didn't.
- **The name test** is a basic fairness check: identical qualifications with a different name (and implied gender or origin) give the same result to within 0.2 points. The name isn't a feature. It's a small test (35 cases), so it's a good sign and not proof of fairness.
- **ALL CAPS** moves the score the most (1.8 points). A few aliases are case-sensitive on purpose (e.g. "React" vs the verb "react"), so all-caps text loses a few skill matches. It's documented as a limitation; the tolerance is set looser for this kind of formatting.

## 4. Bugs these tests found, and what I did

1. **Unfamiliar skills were never matched (0/7).** The JD's requirement for a new tool was captured, but it was only checked *semantically*. A made-up word has no meaningful embedding, so even a word-for-word mention scored below the threshold.
   - **Fix:** unfamiliar requirements are first checked for the literal phrase (whole-word, case-insensitive), then semantically.
   - The same visual check of the UI showed **"A/B testing" producing a bogus "B testing" requirement**. Fix: short slash pairs (A/B, I/O, CI/CD) are no longer split.

2. **Avoiding train/serve skew.** These fixes change how a feature is computed (`unknown_cov`, which changed in 2.1% of training pairs). Patching only `predict()` would have meant the model saw different feature definitions at prediction time than in training. So the **whole pipeline was rebuilt and retrained** (features → models → calibration → evaluation → explanations → these tests). The final model and every reported number come from that rebuild.

## 5. Generalisation to unseen data: summary across modules

| Unseen data | Result | Where |
|---|---|---|
| unseen job descriptions (test split) | macro-F1 0.474 | Module 6 |
| unseen resumes **and** JDs (strict split) | macro-F1 0.455 | Module 6 |
| a different source (external set) | ROC-AUC 0.58, Spearman with GPT-4o 0.54 (weak; domain shift) | Module 6 |
| hand-written pairs, 3 unfamiliar roles | 7/7 correct rankings | this module |

No retraining or manual change is needed for any new resume or job description: `predict()` handles each one with the same saved model.

## 6. Automated test suite

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

| File | What it covers |
|---|---|
| `test_data_cleaning.py` | text normalisation, PII redaction, duplicate keys |
| `test_extractors.py` | skill aliases and false-positive guards (C vs C++, "excel" the verb, CV ≠ computer vision), experience years, education levels, job family |
| `test_nlp_pipeline.py` | sections, mandatory vs preferred, boilerplate, slash handling, PDF errors, all 4 ledger states, features |
| `test_model_utils.py` | score definition, calibration error, decision weights |
| `test_predict.py` | output schema, ranking, missing info vs mismatch, unfamiliar skills, contradictions, every input error, PDF = text, name invariance, determinism, exact explanations |
| `test_api.py` | UI routes, JSON and file endpoints, validation errors, bad PDF |
