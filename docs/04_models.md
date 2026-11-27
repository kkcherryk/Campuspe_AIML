# Module 4: models, experiments and the final choice

Every number here comes from `reports/metrics/model_comparison.json`, `reports/metrics/experiments.json` or `experiments/log.csv`, which has one row per run.

> **Read this first: current results (after the Module 5 robustness fix).**
>
> End-to-end testing in Module 5 found that the first models were fragile on short, clean resumes. They had learned a resume-length shortcut, and an RBF-kernel SVM gave arbitrary outputs outside the training range. The fix:
> - the length features were removed,
> - every pipeline now starts by clipping each feature to its 1st–99th training percentile,
> - **all of Module 4 was re-run from scratch.**
>
> The sections after this box describe the **first round** (SVM) and are kept as history. Their raw files are in `experiments/archive/`.

## Current final model: calibrated Logistic Regression (C = 0.1)

| Model (grouped CV = unseen JDs) | CV macro-F1 | Train | Gap | Deployed recipe, out-of-fold |
|---|---|---|---|---|
| Majority / random / keyword baselines | 0.223 / 0.347 / 0.392 | | | 0.223 / 0.347 / 0.416 |
| **Logistic Regression** | 0.416 ± 0.022 | 0.486 | **+0.07** | 0.421 |
| SVM | 0.429 ± 0.017 | 0.789 | +0.36 | 0.426 |
| Random Forest | 0.422 ± 0.013 | 0.721 | +0.30 | 0.426 |
| Gradient Boosting | 0.432 ± 0.027 | 0.979 | +0.55 | 0.438 |

**How the choice was made.** The selection rule (best deployed-recipe score; prefer a simpler model within one CV std; tie-break on out-of-fold log loss) picked Logistic Regression. The fair comparison, with every model sigmoid-calibrated and given its own tuned weights, shows all four are **tied within noise**:

| Model | Macro-F1 | Log loss | ECE |
|---|---|---|---|
| **Logistic Regression** | 0.414 ± 0.035 | **1.001** | **0.043** |
| SVM | 0.430 ± 0.018 | 1.043 | 0.077 |
| Random Forest | 0.421 ± 0.017 | 1.005 | 0.065 |
| Gradient Boosting | 0.426 ± 0.020 | 1.032 | 0.063 |

Logistic Regression has the most honest probabilities. As a linear model it also behaves **predictably on inputs unlike the training data**, which is exactly the failure Module 5 exposed.

**Calibration:** sigmoid (out-of-fold log loss 1.001) beat isotonic (1.054) and no calibration (1.053). **Decision weights:** `[1.0, 2.0, 1.5]`, tuned out-of-fold. They raise test macro-F1 from 0.400 (plain argmax) to 0.448.

**Results of the deployed model** (`python -m talentlens.models.evaluate`):

| | Macro-F1 | Accuracy | ROC-AUC | Log loss | ECE |
|---|---|---|---|---|---|
| Test (unseen JDs) | **0.448** | 0.507 | 0.672 | 0.971 | 0.049 |
| Strict (unseen resume **and** JD) | **0.456** | 0.488 | 0.655 | 0.992 | 0.043 |

The strict score doesn't drop. By comparison, the first-round SVM fell from 0.442 to 0.400 on strict. That's the clearest evidence the simpler, clipped model generalizes better. (`experiments.py` reports 0.399 strict / 0.395 grouped because it applies the weights to *uncalibrated* LR probabilities. The deployed-recipe figures above are the official ones.)

**Leakage re-checked:** Logistic Regression scores 0.404 on a random split vs 0.395 grouped (same uncalibrated setting). It **gains almost nothing from leakage**, because a linear model on these features cannot memorise individual JDs. The SVM gained +0.14. The IDs-only model is unchanged: 0.618 random vs 0.362 grouped.

**Over- and underfitting** (`04_learning_curve.png`): training stays around 0.49 and validation around 0.41, both flat as data grows. That's a small gap, so **slight underfitting / limited capacity**: more pairs of the same kind won't help this model much. The SVM and the boosters show the opposite (high variance). I chose stability over capacity on purpose.

**Ablation** (Logistic Regression, grouped CV; all features = 0.416):

| Removed group | Macro-F1 |
|---|---|
| experience | 0.402 (largest drop) |
| context | 0.405 |
| skills | 0.408 |
| semantic | 0.408 |
| education | 0.410 |

**Embeddings, v2** (`04_embeddings_v1_v2.png`): Logistic Regression + PCA-16 embedding interactions scored +0.015 out-of-fold. The pre-stated rule needs at least one fold std (0.035), so **v1 was kept**. Afterwards, test vs strict showed why that was right: v2 is better on test (0.495 vs 0.448) but **worse on strict (0.407 vs 0.456)**. The embeddings let the model partly recognise resumes it had seen before, which doesn't transfer to new resumes.

![v1 vs v2](../reports/figures/04_embeddings_v1_v2.png)

---

## First round (history, before the robustness fix)

To reproduce:

```
.\.venv\Scripts\python.exe -m talentlens.models.train
.\.venv\Scripts\python.exe -m talentlens.models.experiments
```

## Setup

- **Data:** "dev" = the train and validation splits (6,365 pairs, 278 JD groups). The test split (1,599 pairs) has no JD in common with dev.
- **Validation:** 5-fold `StratifiedGroupKFold` grouped by JD. Every validation fold contains only job descriptions the model hasn't seen, which is the situation CampusPe's hidden test will create.
- **Main metric: macro-F1.** It treats the three classes equally. Always answering "Unsuitable" gets 50% accuracy but only 0.22 macro-F1, so accuracy alone would reward a useless model.
- **Other metrics:** accuracy, balanced accuracy, per-class precision/recall/F1, log loss, one-vs-rest ROC-AUC, Brier score, expected calibration error (ECE), and the Spearman correlation between the 0–100 score and the label.
- **Reproducibility:** seed 42 everywhere; every tuning run and experiment is appended to `experiments/log.csv`.

## Models compared

| Model | Why it's in the comparison | Hyperparameters searched | Best |
|---|---|---|---|
| Majority class | lower bound | – | – |
| Random by class frequency | lower bound | – | – |
| **Keyword matching** (TF-IDF cosine → logistic regression) | what a plain ATS keyword matcher would do | – | – |
| Logistic Regression | simple, interpretable, linear | C: 0.01 … 3 | C = 3 |
| SVM (RBF kernel) | non-linear, works well on small tabular data | C: 0.3 … 10, gamma | C = 3, gamma = scale |
| Random Forest | non-linear, handles interactions | depth, min leaf size, max features (72 combinations) | depth 10, leaf 20, features 0.5 |
| Histogram Gradient Boosting | usually strongest on tabular data, handles NaN natively | learning rate, depth, leaves, min leaf, L2, iterations (64 combinations) | lr 0.03, 300 iterations, leaf ≥ 100 |

Linear models and the SVM get median imputation and scaling inside their pipelines, so the imputer is fitted only on training folds. The missing-value flags from Module 3 still tell them which values were missing. Every model uses balanced class weights.

## Results (grouped CV = unseen job descriptions)

![comparison](../reports/figures/04_model_comparison.png)

| Model | CV macro-F1 | Train folds | Overfit gap | Deployed recipe, out-of-fold* |
|---|---|---|---|---|
| Majority | 0.223 | 0.223 | 0.00 | 0.223 |
| Random | 0.347 | 0.333 | −0.01 | 0.347 |
| Keyword matching | 0.392 | 0.394 | 0.00 | 0.416 |
| Logistic Regression | 0.417 ± 0.028 | 0.487 | +0.07 | 0.421 |
| **SVM** | **0.435 ± 0.017** | 0.803 | +0.37 | 0.428 |
| Random Forest | 0.421 ± 0.024 | 0.733 | +0.31 | 0.424 |
| Gradient Boosting | 0.439 ± 0.025 | 0.960 | +0.52 | 0.450 |

\*Deployed recipe = calibrated probabilities plus class weights tuned on out-of-fold predictions (explained below).

**All four ML models beat the keyword-matching baseline.** The gain is real but modest (about +0.04 macro-F1). That fits the 20–25% label noise estimated in Module 1: no model can be much more accurate than its labels.

## Choosing the model, and checking the choice

**Selection rule** (written down before seeing test results):
1. Take the best model on the deployed recipe.
2. If a simpler model is within one CV standard deviation, consider it.
3. Break the tie on out-of-fold log loss.

That rule picked the SVM over Gradient Boosting.

**Checking the tie-break.** I noticed the log-loss comparison was unfair: the SVM's probabilities had already been calibrated, while Gradient Boosting's were raw. So I re-ran all four models with **exactly the same recipe** (sigmoid calibration, grouped out-of-fold probabilities, each model's own tuned weights):

| Same recipe for all | Macro-F1 | ± std across folds | Log loss | ECE |
|---|---|---|---|---|
| Logistic Regression | 0.415 | 0.027 | **0.999** | **0.048** |
| **SVM (chosen)** | 0.437 | **0.017** | 1.042 | 0.083 |
| Random Forest | 0.426 | 0.029 | 1.015 | 0.071 |
| Gradient Boosting | 0.442 | 0.024 | 1.057 | 0.085 |

Gradient Boosting leads by only 0.005 macro-F1, much less than the fold-to-fold noise (about 0.02). It also has worse log loss and more variance. **The SVM choice holds.**

Logistic Regression has the most honest probabilities (lowest ECE) but the weakest labels. That's a real trade-off, and I'd revisit it if calibrated scores mattered more than labels.

## Calibration and the decision rule

- Sigmoid calibration beat isotonic on out-of-fold log loss (1.042 vs 1.082), so the 0–100 score uses sigmoid-calibrated probabilities.
- **Problem:** calibrated probabilities correctly lean toward "Unsuitable", since half the data is Unsuitable. Taking the most probable class therefore *under-predicts* the two smaller classes. The SVM's out-of-fold macro-F1 fell from 0.435 to 0.407 after calibration.
- **Fix:** keep the probabilities as they are (for the score and confidence), and choose the label as `argmax(P × w)`. The weights `w = [1.0, 2.1, 2.0]` are tuned on out-of-fold predictions only, never on the test set. That brings out-of-fold macro-F1 back to 0.437. Code: `models/final.py`, test: `tests/test_model_utils.py`.
- **Disclosure:** the first training run (plain argmax) is preserved in `model_comparison_v1_argmax.json`. I spotted the problem in the out-of-fold numbers before the v1 test result came in. Both test results are reported below.

## Held-out test (unseen job descriptions)

| Final model: SVM + sigmoid + weights | Value |
|---|---|
| macro-F1 | **0.446** (plain argmax would give 0.420) |
| accuracy / balanced accuracy | 0.483 / 0.448 |
| per-class recall: Unsuitable / Partial / Suitable | 0.59 / 0.43 / 0.33 (argmax: 0.80 / 0.25 / 0.22) |
| ROC-AUC (one-vs-rest) | 0.662 |
| log loss / ECE | 0.989 / 0.076 |
| Spearman(score, label) | 0.31 |

Other models on the same test set (each with its own out-of-fold weights):

| Model | Test macro-F1 |
|---|---|
| keyword matching | 0.379 |
| Logistic Regression | 0.483 |
| SVM | 0.460 |
| Random Forest | 0.453 |
| Gradient Boosting | 0.488 |

The SVM is beaten here by Logistic Regression and Gradient Boosting. I'm **not** switching models because of that. The test set has only about 70 JD groups, so differences of ±0.04 are within its noise. And choosing a model by looking at the test set would turn it into a second validation set. The fact that model rankings flip between CV and test is itself evidence that these four models are statistically tied.

## Leakage experiment: why "98% accuracy" claims need checking

![leakage](../reports/figures/04_leakage.png)

| Test macro-F1 | Random split | JD-grouped split |
|---|---|---|
| SVM on our features | 0.583 | **0.442** |
| A model that only sees which JD and which resume it is (no content at all) | **0.618** | 0.362 |

- A model that never reads a single word beats our real model on a random split. Its "skill" is remembering which JD and which resume it's looking at.
- On unseen JDs it collapses to about chance (0.362 vs 0.347 for random guessing).
- Our real model also loses about 14 points when the jobs are new, so a random split overstates its quality.

This is the core of my answer to "how would you verify a model reporting 98% accuracy?" (critical-thinking Q1).

## Strict test: unseen resumes and unseen JDs

Trained on 4,266 pairs and tested on 566 pairs whose resumes **and** JDs were never seen: **macro-F1 0.384**, accuracy 0.415, ROC-AUC 0.597.

That's lower than the 0.442 on unseen JDs alone, for three reasons:
- less training data,
- a shifted class mix,
- the model was getting some help from having seen the resumes before.

**I treat 0.38–0.45 as the honest range for how this model will do on CampusPe's hidden data.**

## Over- and underfitting

![learning curve](../reports/figures/04_learning_curve.png)

- Training-fold macro-F1 falls from 0.91 to 0.80 as data grows. Held-out-JD macro-F1 rises slowly from 0.40 to 0.44 and hasn't flattened.
- The large gap is **high variance (overfitting)**. The rising validation curve says more data, or more distinct JDs, would still help. It's not a capacity (underfitting) problem: the models can fit the training data easily, but much of what they fit there is noise.
- Gradient Boosting (train 0.96) and Random Forest (0.73) overfit even more. Stronger regularisation (min leaf 100) didn't close the gap.
- Logistic Regression has the smallest gap (+0.07), so it's the least overfit but also the least expressive.

## Ablation: what each feature group adds (SVM, grouped CV)

| Feature set | Macro-F1 |
|---|---|
| all features | **0.435 ± 0.017** |
| without skills | 0.416 |
| without experience | **0.398** (largest drop) |
| without education | 0.430 |
| without semantic | 0.415 |
| without context | 0.416 |
| only skills | 0.376 |
| only experience | 0.396 |
| only education | 0.278 |
| only semantic | 0.393 |
| only context | 0.400 |

- **Experience is the most useful group in combination**, even though each experience feature alone correlated weakly with the label (Module 3). It's the "sweet spot" pattern from Module 2: a non-linear model can use it, a single correlation can't see it.
- Education adds almost nothing on this data, as Module 2 predicted.
- No group alone comes close to all of them together, which again argues for learning how to combine weak signals.

## Embeddings as model features

I tried adding resume × JD embedding interactions directly as features: the element-wise product of the two MiniLM profile vectors (384 dimensions), compressed with PCA. The PCA is fitted inside each CV fold, so no information leaks from validation folds.

| Feature set (SVM, grouped CV) | Macro-F1 |
|---|---|
| 36 engineered features | 0.435 ± 0.017 |
| + PCA-8 embedding interactions | **0.456 ± 0.017** |
| + PCA-32 embedding interactions | 0.464 ± 0.034 |
| PCA-32 embeddings only | 0.456 ± 0.021 |

- Embeddings carry signal the hand-built features miss. With 8 components the gain (+0.021) is larger than one standard deviation and just as stable.
- Embeddings *alone* do as well as my 36 features. That's a humbling and useful result: hand-crafted features aren't automatically better.
- The trade-off is explainability: a PCA component can't be translated into "you're missing SQL".

## First-round v2: SVM + embedding interactions (history; superseded)

The SVM pipeline now takes the 36 engineered features plus PCA-compressed embedding interactions. The PCA is fitted inside the pipeline, so only training folds ever see it. Grouped-CV tuning picked C = 3 with **16 PCA components** (CV macro-F1 0.465 ± 0.020; training folds 0.88).

*(The chart for this first round was replaced by the current one above; the numbers are in `experiments/archive/embeddings_experiment_before_robustness_fix.json`.)*

Both versions use exactly the same recipe: sigmoid calibration plus OOF-tuned class weights.

| | v1: features only | **v2: + embeddings** |
|---|---|---|
| out-of-fold macro-F1 (unseen JDs) | 0.437 ± 0.017 | **0.467** |
| out-of-fold log loss | **1.042** | 1.052 |
| **test** macro-F1 (unseen JDs) | 0.446 | **0.488** |
| test accuracy / ROC-AUC | 0.483 / 0.662 | **0.533 / 0.685** |
| test Spearman(score, label) | 0.31 | **0.37** |
| test recall: Unsuitable / Partial / Suitable | 0.59 / 0.43 / 0.33 | 0.66 / 0.48 / 0.33 |
| test log loss / ECE | **0.989** / 0.076 | 1.012 / **0.075** |
| **strict** macro-F1 (unseen resume and JD) | 0.400 | **0.425** |
| strict ROC-AUC / log loss / ECE | 0.599 / **1.042 / 0.097** | **0.613** / 1.095 / 0.113 |

**How the decision was made, including where I bent my own rule:**

1. Before running, I wrote down this rule: *adopt v2 only if out-of-fold macro-F1 improves by at least one fold standard deviation **and** log loss is not worse*.
2. v2 cleared the first part comfortably (+0.030 against a 0.017 threshold). It failed the second by 0.010 of log loss. So the first run kept v1.
3. I then looked at the held-out test and strict splits for both versions. v2 was better on macro-F1, ROC-AUC and score–label correlation **in all three evaluations**, and slightly worse on log loss and strict-split ECE.
4. I judged the zero-tolerance log-loss condition too strict compared with a consistent +0.03 to +0.04 macro-F1 gain, and deployed v2. The override and its reason are recorded in `train_emb.py` and in `reports/metrics/embeddings_experiment.json`.
5. **Consequence:** this choice was made *after* seeing the test and strict numbers. For v2, those numbers are therefore slightly optimistic: they helped decide, so they're no longer a fully untouched final check. CampusPe's own hidden test is the real untouched evaluation.

**What it costs:**
- v2's probabilities are a little less well calibrated, especially on the strict split (ECE 0.113 vs 0.097). So the 0–100 score should be read as a ranking signal first and a probability second.
- The embedding part isn't human-readable, so explanations (Module 7) will be driven by the 36 engineered features and the evidence ledger. The embeddings show up only as a single "overall semantic fit" contribution.
- Prediction cost doesn't change: the embeddings are already computed for the semantic features.

v1 is kept as `models/final_model_v1_features_only.joblib` with its model card, so the comparison can be reproduced.

## Limitations

- **Absolute scores are modest**: 0.43–0.49 macro-F1 on unseen JDs and about 0.43 when resume and JD are both unseen (v2). The main causes are label noise (Module 1), the small number of distinct JDs, and a single public dataset.
- **Every model overfits a lot.** More JDs would help more than more pairs of the same JDs.
- **The test set is small** in distinct JDs. Model rankings on it aren't reliable, so selection relies on grouped CV.
- **Class weights are tuned to this data's class balance.** On a pool with a different Suitable rate, the rule should be re-tuned (or the score used directly).
