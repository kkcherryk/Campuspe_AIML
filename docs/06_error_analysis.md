# Module 6: evaluation and error analysis

- Code: `src/talentlens/models/evaluate.py`
- Numbers: `reports/metrics/evaluation.json`
- Hard cases: `reports/error_cases.json`

Everything here is on data the final model never trained on.

## 1. Headline results

| Evaluation | Macro-F1 | Accuracy | ROC-AUC | Log loss | ECE |
|---|---|---|---|---|---|
| Test: unseen JDs (1,599 pairs) | **0.474** | 0.520 | 0.672 | 0.971 | 0.046 |
| Strict: unseen resumes **and** JDs (566 pairs) | **0.455** | 0.482 | 0.656 | 0.993 | 0.030 |
| Random-guess baseline | 0.333–0.347 | | 0.50 | | |
| Keyword-matching baseline (test) | 0.379 | | 0.58 | | |

Per-class results on test:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Unsuitable | 0.63 | 0.66 | 0.65 |
| Partially Suitable | 0.43 | 0.46 | 0.45 |
| Suitable | 0.36 | **0.31** | 0.33 |

![confusion](../reports/figures/06_confusion_matrices.png)

**Reading the confusion matrix:**
- Errors aren't limited to neighbouring classes. On test, 145 Unsuitable pairs were called Suitable and 167 Suitable pairs were called Unsuitable: 312 of the 767 errors. (An earlier version of this page said such swaps were rarer; that was wrong.)
- **"Suitable" is the weak class**: only about a third of truly Suitable pairs are recognised; most of the rest are predicted Partial or Unsuitable. That matches Module 1, where the Suitable labels looked the noisiest (about 4 in 10 questionable on manual reading).

## 2. Calibration and external data

![calibration and external](../reports/figures/06_calibration_and_external.png)

**Calibration.** The reliability curve follows the diagonal (ECE 0.046). When the model says 60%, it's right about 60% of the time, so the probabilities can be taken at face value.

**External, out-of-distribution test** (622 pairs; GPT-4o-written JDs, Pakistani resumes, never used anywhere in training):

| Measure | Value |
|---|---|
| ROC-AUC, "JD written for this resume" vs "random JD" | **0.584** |
| keyword-only (TF-IDF) AUC on the same task | 0.623 |
| Spearman with GPT-4o's own 0–10 score | **0.541** |
| mean score: matched / mismatched | 47.2 / 43.6 |
| predicted Unsuitable: matched / mismatched | 19% / 37% |

This is the **weakest result in the project, and I'm reporting it as such**.
- On this very different data the model separates matches from mismatches only slightly better than chance, and *worse than plain keyword overlap*.
- It still ranks pairs in broadly the same order as GPT-4o (ρ = 0.54).

Likely causes:
1. **The "mismatch" JDs are mostly from the same broad business domain** as the resume (sales, business development), so field-level features don't separate them.
2. **The training labels encode one dataset's notion of fit**, which doesn't transfer perfectly.
3. **The format is different**: markdown JDs and different resume conventions, so parsing is less complete.

**What it means for CampusPe:** expect lower performance than on the in-distribution test if their data differs a lot from this dataset. **Measurable fix:** re-fit only the calibration and decision weights (not the whole model) on 100–200 labelled CampusPe pairs, then check external-style AUC and ECE before and after.

## 3. Performance across slices (test)

![families](../reports/figures/06_by_job_family.png)

**By job family:**

| JD family | Pairs | JDs | Macro-F1 |
|---|---|---|---|
| Accounting & Finance | 311 | 24 | **0.645** |
| Software Engineering | 391 | 13 | 0.509 |
| Engineering & Trades | 70 | 7 | 0.479 |
| Project & Product Mgmt | 291 | 8 | 0.428 |
| **Data & Analytics** | 362 | 9 | **0.371** |
| Other / HR | 94 / 68 | 2 / 1 | 0.29 / 0.24 (too few JDs to trust) |

**Is the information there?**

| Experience info | Pairs | Macro-F1 |
|---|---|---|
| both resume and JD state years | 944 | **0.539** |
| JD states no years | 623 | **0.386** |

**Same vs different field:** 0.46 vs 0.42 macro-F1. Being in the same field doesn't make the decision easier. Same-field pairs are where the hard Partial-vs-Suitable calls happen.

**By confidence:**

| Conformal set size | Pairs | Accuracy |
|---|---|---|
| 1 label ("high" confidence) | 434 | **0.70** |
| 2 labels ("medium") | 703 | 0.46 |
| 3 labels ("low") | 462 | 0.45 |

The confidence signal is meaningful: when the model says it's sure, it's right much more often.

There's a catch, though. Confident single answers are almost always **"Unsuitable"**: only 0.9% of them say Suitable. The model can be sure that someone does *not* fit; it is rarely sure that someone *does*. Given the noisy Suitable labels, that's the honest behaviour, and it matches how a screening tool should be used (to rule out, not to auto-hire).

**Takeaways:**
- The model is strongest when the JD states concrete requirements (years, named skills).
- It's weakest for **Data & Analytics** JDs, where titles and skills overlap heavily (data analyst vs data engineer vs data scientist) and seniority decides fit.
- Families with only 1–2 JDs can't be judged; their numbers are reported but not interpreted.

## 4. Error analysis: hard cases

`evaluate.py` picks the most confident mistakes of each type plus some structurally interesting pairs. All 12 are in `reports/error_cases.json`. They fall into **six patterns**.

### Case 1. Confident false "Suitable": the seniority requirement isn't modelled
*Error cases #0, #1, #2*

- **What happened:** experienced data engineers (5–8+ years, Hadoop/Spark/warehousing) paired with *"Senior Manager, Data Architecture & Data Engineering"* and *"Lead Data Engineer"* roles. True label: Unsuitable. Predicted: Suitable, P(Suitable) ≈ 0.60–0.62.
- **Evidence:** mandatory skill coverage 0.92–1.0, same family, high semantic similarity (0.69–0.78).
- **Root cause:** the features measure *what* the candidate knows, not the *level* of the role. Leading teams, owning architecture and managing a function aren't extracted as requirements. Two of the three rows also share one resume, so a single resume drives several errors. Some may simply be label noise, but the pattern is consistent.
- **Measurable fix:** extract a seniority level (intern/junior/mid/senior/lead/manager) from the JD title and the resume's recent titles, and add "level gap" and "has management experience" features. **Target:** fewer confident false Suitables in the Data & Analytics slice, and that slice's macro-F1 (0.371) going up.

### Case 2. Confident false "Unsuitable" that are almost certainly label noise
*Error cases #3, #4*

- **What happened:** an *instructional coach* labelled Suitable for *Lead Data Engineer*, and a *secretary / receptionist* labelled Suitable for a *data labs* role at a pharma company. The model says Unsuitable at 0.72–0.73.
- **Evidence:** zero mandatory skill coverage, different families, low semantic similarity.
- **Root cause:** the model is right and the label looks wrong. This matches the Module 1 manual audit (Suitable labels had the most questionable cases).
- **Measurable fix:** run a confident-learning pass. Flag pairs where cross-validated P(given label) is very low, re-label 100 of them by hand, and measure how often the label really was wrong. If the rate is high, train with those pairs down-weighted and compare grouped-CV macro-F1.

### Case 3. Transferable management experience undervalued
*Error case #5*

- **What happened:** an experienced business executive (P&L, strategic alliances) labelled Suitable for a *Software Development Manager* role whose stated must-have is *"staff management & development"*. Predicted Unsuitable (0.71).
- **Evidence:** mandatory coverage 0.06. The extracted skills are technical; the management requirement barely registers.
- **Root cause:** the taxonomy and requirement parser favour named technical skills. People-management requirements are paraphrased in many ways and aren't weighted as a requirement type.
- **Measurable fix:** classify each requirement sentence as *technical / management / domain / soft*, and compute coverage per type. **Target:** fewer false Unsuitables where the JD's must-haves are mostly management.

### Case 4. Partial vs Suitable confusion; a big experience shortfall isn't a hard stop
*Error cases #6, #7*

- **What happened:** two Partially Suitable pairs predicted Suitable for a "Lead Data Engineer, 8 to 10 years" role. In #7 the candidate is **5 years short** (`exp_gap = −5`) but has good skill and semantic match, and P(Suitable) = 0.53.
- **Root cause:**
  - Partial vs Suitable is the noisiest boundary in the labels.
  - In a **linear** model, a large experience shortfall is just one term that strong skills can outweigh. Recruiters often treat it as a ceiling ("can't be fully suitable if 5 years short").
- **Measurable fix:** add an interaction feature (`mand_cov × exp_meets`) or a cap on P(Suitable) when `exp_short ≥ 3`. Alternatively use an ordinal model, since the classes are ordered. **Target:** a lower Partial→Suitable confusion rate (currently 10%) without losing Suitable recall.

### Case 5. JD parsing found no skills, so the model is nearly blind
*Error cases #10, #11*

- **What happened:** two QA / test-automation engineers (Selenium, WebDriver) labelled Suitable for a software role at a content-creator platform. Predicted Unsuitable / Partial.
- **Evidence:** the JD has **zero extracted mandatory skills** (`n_mand_skills_log = 0`). It opens with a long "Who we are" section and states requirements in prose.
- **Root cause:** with no skills or years found, most skill and experience features are empty or neutral. The model then falls back on similarity and job family, and gets the family wrong (QA vs Software Engineering).
- **Measurable fix:**
  - when the JD yields fewer than 2 skills, extract unfamiliar requirement phrases from *every* sentence, not only cue phrases;
  - treat QA as a sub-family of software.

  **Target:** macro-F1 on the "JD has no taxonomy skills" slice, plus the share of JDs with at least 3 extracted requirements.

### Case 6. Coverage computed over one or two skills is fragile
*Error cases #8, #9*

- **What happened:** an accountant (#9) gets 100% mandatory coverage on a *Business Analyst Lead* JD. The JD had only **one** extracted skill ("Business Analysis"), matched semantically, not exactly. The model still leaned Partial (0.36).
- **Root cause:** a ratio over 1–2 skills jumps between 0 and 1 and carries little information, yet the model can't tell a 1/1 coverage from a 10/10 coverage.
- **Measurable fix:** smooth coverage toward the dataset average when the skill count is small, e.g. `(matched + 1) / (n + 2)`. That's a cheap change. **Target:** grouped-CV macro-F1 on pairs with 2 or fewer mandatory skills.

## 5. Summary of failure causes

| Cause | Cases | Share of the problem | Fix | How to measure |
|---|---|---|---|---|
| Label noise | 2 (and part of 1, 4) | large: Module 1 audit ≈ 20–25% | confident-learning flagging + relabel 100 | label-error rate on the sample; CV macro-F1 |
| Role level / seniority not modelled | 1 | Data & Analytics slice | seniority + management features | slice macro-F1; confident false-Suitable count |
| Requirement types not distinguished | 3 | management-heavy JDs | per-type coverage | false-Unsuitable rate on those JDs |
| Linear model can't express "hard stops" | 4 | Partial ↔ Suitable | interaction / cap / ordinal model | adjacent-class confusion rate |
| Sparse JD parsing | 5 | JDs with 0–1 skills | broader requirement extraction | slice macro-F1 |
| Small-denominator ratios | 6 | JDs with 1–2 skills | smoothed coverage | slice macro-F1 |
| Domain shift | external data | 0.58 AUC | recalibrate on target data | external AUC / ECE before vs after |

None of these were "fixed" after looking at the test set. They're recommendations. Each comes with the exact slice and metric that would show whether it worked, measured on grouped CV first and only then on a fresh test.
