# Critical-thinking answers

Each answer is backed by what actually happened in this project, with the file the evidence comes from.

---

## 1. How would you verify whether a model reporting 98% accuracy is reliable?

I'd assume it's wrong until proven otherwise, and check these things in this order.

**a) Is the test set really unseen?** Check whether the same job descriptions or resumes appear in both training and test.
- In this dataset, the published train/test split reuses a training resume in **1,758 of 1,759 test rows** (`docs/01_dataset.md`).
- I trained a model that only knows *which* JD and resume it's looking at (it never reads a word). On a random split it scored **0.618 macro-F1, better than my real model**. On a split where test JDs are unseen it dropped to **0.362**, chance level (`docs/04_models.md`, leakage experiment).
- A random split overstated my own first model by about 14 points (0.583 vs 0.442).
- So the first step is: **re-split by group** (JD, resume, or both) and re-measure. 98% that becomes 60% under a grouped split was memorisation.

**b) Is accuracy the right number?** Here, half the pairs are "Unsuitable". A model that always says "Unsuitable" gets **50% accuracy but 0.22 macro-F1**. I'd ask for macro-F1, per-class recall and the confusion matrix. My final model has Suitable recall of only 0.31, which a single accuracy number would hide.

**c) Compare against dumb baselines.** Majority class, random guessing and keyword overlap (0.22 / 0.35 / 0.38 macro-F1 here). A big number means nothing until you know what a trivial approach gets.

**d) Can the labels even support 98%?** I read 30 sampled labels and judged about 20–25% to be questionable (`docs/01_dataset.md`). On data like that, 98% almost certainly means the model learned the noise, or something leaked.

**e) Test outside the training distribution.**
- On a *strict* split (unseen resumes **and** unseen JDs), my model scores 0.455.
- On an external dataset from a different source, ROC-AUC drops to 0.58 (`docs/06_error_analysis.md`).
- A reliable model should degrade gracefully, not collapse.

**f) Probe its behaviour, not just its score.** My first model would have looked fine on test metrics, yet it called a near-perfect short resume "Unsuitable, high confidence", because it had learned a resume-**length** shortcut (`docs/05_prediction.md`). Behaviour tests catch this kind of thing:
- remove a required skill → the score must not rise
- change only the name → the score must not change

My final model passes all of them (`docs/09_testing.md`).

**g) Check that the probabilities are calibrated.** "98% confident" should be right 98% of the time. Check this with a reliability diagram and expected calibration error (mine: ECE 0.046).

---

## 2. How would you identify the root cause of incorrect predictions?

Treat it like debugging: go from patterns down to single cases, and from the output back to the input.

1. **Slice the errors.** In `docs/06_error_analysis.md`, errors aren't uniform:
   - macro-F1 is **0.54 when both resume and JD state years of experience**, and **0.39 when the JD doesn't**;
   - **Data & Analytics JDs** score only **0.37**.

   Slices tell you *where* to look.
2. **Pick the most confident mistakes.** These are the most informative: the model was sure and wrong. I took the top-confidence false "Suitable" and false "Unsuitable" cases, plus structurally odd ones (high coverage but Unsuitable, zero coverage but Suitable).
3. **Trace each one through the pipeline, layer by layer:**
   - **Input / parsing:** did the JD parser find any requirements? In two QA-engineer cases it found **zero skills**, so the model was nearly blind.
   - **Features:** were they computed correctly? The evidence ledger quotes the resume line behind every match, so wrong matches are visible (e.g. "analysis" matching "Business Analysis" at 0.72, which I then excluded).
   - **Model:** given correct features, was the decision reasonable? The exact Shapley explanation shows which feature group drove the score. In one case a 5-year experience shortfall was outweighed by strong skills, because a linear model can't express a "hard stop".
   - **Label:** is the label itself right? Two "confident errors" (an instructional coach and a receptionist labelled Suitable for data-engineering roles) are almost certainly **label noise**; the model was right.
4. **Group them into causes.** My 12 cases fell into 6 patterns (seniority not modelled, label noise, management requirements under-weighted, no hard stops, sparse JD parsing, coverage over 1–2 skills). Each comes with a fix and the metric to check it.
5. **Confirm with a controlled experiment, not a story.** For the length shortcut I changed *only* the length feature and watched P(Unsuitable) move from 0.65 to 0.27. That proved the cause before I changed anything.

---

## 3. How would you improve performance without collecting additional data?

Several things I actually did, with measured effects:

| Change | Effect | Where |
|---|---|---|
| Fix the **decision rule**: keep calibrated probabilities, but tune class weights out-of-fold for the label | test macro-F1 **0.405 → 0.474** (no new data, no retraining) | `docs/04_models.md` |
| **Remove spurious features + clip inputs to the training range** | fixed the short-resume failure; strict split for the final model 0.455 vs 0.400 for the first SVM | `docs/05_prediction.md` |
| **Better features from the same text**: experience *fit* (gap, short, over) instead of raw years; coverage ratios instead of counts | experience group is the most useful in the ablation (removing it costs the most) | `docs/04_models.md` |
| **Calibrate thresholds from data** instead of guessing: semantic skill threshold tuned on hard negatives | 0.32 (would over-claim skills) → 0.51 at 92% precision | `docs/03_features.md` |
| **Fix the parsers using error analysis**: un-gluing headers, literal match for unknown tools | education detected in 91% of resumes instead of 51%; the unfamiliar-skill test went from 0/7 to 7/7 | `docs/02`, `docs/09` |
| **Choose the model for robustness, not only peak score** (the four models were tied within noise) | the linear model gains nothing from leakage and holds up on unseen resumes | `docs/04_models.md` |

Next steps that still need no new data (from the error analysis):
- **Label-noise handling:** confident learning to flag likely-wrong labels, then down-weight them.
- **Seniority and management features.**
- **Smoothed coverage** for JDs with only 1–2 skills.
- **An ordinal model**, since the classes are ordered.

Each has a named slice and metric that would show whether it worked.

---

## 4. How would your solution handle unseen skills, job roles and candidate profiles?

**Unseen skills.** Three layers:
1. The **taxonomy** (144 skills, about 460 aliases) is a YAML file, so new skills are added without code changes.
2. A skill the taxonomy doesn't know is still captured from the JD as an **unfamiliar requirement** (after cues like "experience with…"). It's then checked **literally** in the resume and **semantically** with MiniLM, using a calibrated threshold.
3. Tested with a made-up tool ("Zephyrix"): required in the JD, mentioned in the resume → `MATCHED` in **7/7** domains (`docs/09_testing.md`).

**Unseen job roles.** The model never sees job titles or field-specific words as features. It sees *relationships*: share of requirements covered, experience fit, semantic similarity, same job family. Those mean the same thing in any field.
- On the hand-written challenge set, **nurse, teacher and chef**, which are rare or absent in training, were each ranked #1 for their own job (7/7 overall; average score 60.6 for matching pairs, 23.4 for the rest).

**Unseen candidate profiles.** The strict split holds out resumes *and* JDs: macro-F1 **0.455**, close to the 0.474 with only JDs held out. A name change moves the score by at most 0.2 points, and formatting changes (PDF, bullets, reordered sections, typos) by at most 0.5.

**Unusual input.** It's validated first:
- gibberish or empty → a clear error
- swapped resume/JD boxes → a warning
- inputs outside the training range → clipped, so the model never extrapolates wildly

**Where it's weaker.** A genuinely different data source (the external set) gets ROC-AUC 0.58. Roles that hinge on seniority or management aren't modelled well. Non-English text isn't supported.

---

## 5. How would you monitor model performance and detect degradation after deployment?

Labels arrive late in hiring (or never), so I'd monitor in three tiers: inputs first, then outputs, then real outcomes.

1. **Input drift (no labels needed).** Log the 34 features per prediction (they're already returned in `predict()["features"]`) and compare their distribution weekly with training, using population stability index or KS tests. I'd watch in particular:
   - **share of JDs with no extracted skills** (parser coverage)
   - **share of features clipped** by `ClipToTrainRange` (out-of-range inputs)
   - **unfamiliar-requirement rate** (new technologies appearing)
   - job-family mix
   - **validation warnings and errors per day** (e.g. a spike in `PDF_TEXT_PARTLY_UNREADABLE` means a new resume template)
2. **Output drift.** Score distribution, label mix, and the **conformal set-size mix**. If "all three labels plausible" rises from about 29% (test) toward 50%, the model is seeing data it's unsure about.
3. **Ground-truth checks.**
   - Collect recruiter decisions (shortlisted / rejected) for a sample.
   - Track macro-F1, ROC-AUC and **conformal coverage** against the 80% target. Coverage falling below target is a statistically grounded alarm.
   - Do it per slice (job family, seniority), because Module 6 showed errors cluster.
4. **Behaviour tests in CI.** Run the Module 9 challenge set on every model or taxonomy change: ranking 7/7, the monotonic tests, name invariance. A failure blocks the release.
5. **What to do when it drifts.** Recalibrate first: refit only the sigmoid calibration and decision weights on recent labelled data (cheap, low risk). Retrain only if recalibration isn't enough. Keep old models versioned (the model card records training data, metrics and date).

---

## 6. What are the three most significant limitations, and how would you address them?

**1. Noisy, single-source labels cap accuracy.**
- *Evidence:* about 20–25% of sampled labels look wrong (`docs/01`). Two of the most confident "errors" are clearly mislabelled (`docs/06`). Hundreds of pairs contradict any sensible rule (Suitable with zero skill overlap). Final macro-F1 is 0.47.
- *Fix:*
  - flag likely label errors with confident learning (out-of-fold P(given label) very low) and re-label a sample by hand to measure the true error rate;
  - train with noisy pairs down-weighted;
  - ideally get CampusPe's own recruiter decisions, even 200 pairs, to recalibrate.
- *Measure:* label-error rate on the relabelled sample; grouped-CV macro-F1 before vs after.

**2. Weak generalisation to a different data source (domain shift).**
- *Evidence:* external dataset ROC-AUC **0.58**, below plain keyword overlap (0.62). The training data is mostly US tech/finance resumes; CampusPe's candidates are likely more junior and Indian.
- *Fix:*
  - recalibrate the probabilities and decision weights on a small labelled CampusPe sample (no full retrain);
  - add a fresher-friendly signal (projects, internships, coursework);
  - extend the taxonomy for Indian education terms (B.Tech/B.E. already covered; add CGPA, college names as context).
- *Measure:* AUC and ECE on that sample, before vs after recalibration.

**3. What the features don't capture: seniority, requirement type, and "hard stops".**
- *Evidence:* the most confident false "Suitable" predictions are experienced engineers labelled Unsuitable for *senior manager / lead* roles. A business executive was under-rated for a software *manager* role. A 5-year experience shortfall was outweighed by strong skills (`docs/06`, cases 1, 3, 4). The linear model can't say "being 5 years short caps you at Partially Suitable".
- *Fix:*
  - extract a seniority level from JD and resume titles, and classify each requirement as technical / management / domain;
  - add interaction features (coverage × meets-experience), or use an ordinal model with monotonic constraints.
- *Measure:* Data & Analytics slice macro-F1 (0.37 now); the Partial→Suitable confusion rate; confident false-Suitable count.

*(Also documented, but less important: rule-based parsing of unusual layouts, English only, no OCR for scanned PDFs, and the semantic skill fallback tuned for precision, which misses about two-thirds of unknown synonyms.)*
