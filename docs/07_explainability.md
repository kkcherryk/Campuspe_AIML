# Module 7: explainability

Every prediction comes with two kinds of explanation, and they're kept separate on purpose:

1. **Evidence** (Modules 3 and 5): which requirements were matched, missing or contradicted, with the exact resume line and JD line. This is deterministic and fully traceable.
2. **Model attribution** (this module): how much each group of features actually moved *this model's* score. It's computed from the real trained model, not written by a rule or an LLM.

- Code: `src/talentlens/inference/explain.py` (per prediction) and `src/talentlens/models/explain_report.py` (global).
- Numbers: `reports/metrics/explainability.json`

## Per-prediction attribution: exact group Shapley values

The engineered features are grouped into **skills, experience, education, semantic relevance and field/context**. Embeddings would form a sixth group if the model used them; the final model doesn't.

- With 5 groups there are only 2⁵ = 32 combinations, so Shapley values are computed **exactly**, with no sampling or approximation.
- A group that is "absent" takes the value of a **typical training pair** (median of each feature).
- **Property:** the group contributions add up exactly to *score(this pair) − score(typical pair)*. The measured additivity error over 300 test pairs is **0.0**.
- Inside each group, single-feature effects ("what if only this feature were typical?") name the specific drivers.
- Everything is scored in **one batched model call**. The first version scored rows one by one and cost 0.6 s; the batched version costs a few milliseconds.

**Why not plain SHAP on every feature?** KernelSHAP is sampling-based, so it's approximate and slow. And individual embedding dimensions mean nothing to a reader. Grouping keeps the result exact, fast and readable.

**Example** (`reports/examples/predict_examples.json`), same resume against three jobs:

| Job | Score | Attribution vs typical pair (35) |
|---|---|---|
| Matching Data Scientist | 68.1, Suitable | semantic **+12.8**, skills **+12.8**, field/context +6.5, education +1.0 |
| Senior Data Engineer (8+ yrs, Spark/Kafka/Scala) | 31.5, Unsuitable | **experience −13.8**, field/context +6.9, semantic +3.6, skills −2.0 |
| ICU Nurse | 15.7, Unsuitable | **experience −11.0**, **semantic −7.9**, skills −1.6 |

For the senior role, the strongest single driver is "meets experience requirement" (−23 points if set to typical). That matches the evidence: 4 years against 8 required is a confirmed mismatch.

## Global view: two independent measures

![global importance](../reports/figures/07_global_importance.png)

| Group | Mean \|Shapley\|, 300 test pairs (points) | Grouped permutation importance: macro-F1 drop |
|---|---|---|
| Experience | **7.0** | 0.038 ± 0.005 |
| Education | 4.7 | **−0.009** ± 0.006 |
| Semantic | 4.6 | 0.008 ± 0.008 |
| Skills | 3.8 | **0.042** ± 0.008 |
| Context | 2.5 | 0.015 ± 0.004 |

**Lesson: "moves the score" and "is useful" are different things.**
- Education has a large average Shapley value, but shuffling it *improves* macro-F1 slightly.
- The breakdown by label shows why. Education adds about +4.5 points for *every* true label (Unsuitable 4.5, Partial 5.3, Suitable 4.6). It shifts scores relative to the typical-pair baseline, but it doesn't separate the classes.
- Skills and experience are what the model's correct decisions actually rely on. That matches the ablation in Module 4, where removing experience costs the most, and the EDA in Module 2, where education was not significant.

![by label](../reports/figures/07_contributions_by_label.png)

## Are the explanations faithful?

| Test (300 test pairs) | Result |
|---|---|
| Additivity (contributions sum to score − baseline) | error **0.0** |
| Resetting the group named as most important vs a random other group | moves the score more in **99%** of pairs (mean 9.7 vs 2.9 points) |
| Agreement with an independent method (permutation importance) | the same top two groups (skills, experience) for *decisions*; differs on education, explained above |

## How it appears in `predict()`

`explanation` contains:
- `summary`: label, score, probabilities and confidence in plain words.
- `supporting_evidence` / `opposing_evidence`: from the ledger (e.g. "6 of 6 mandatory skill requirements are evidenced").
- `model_attribution.group_contributions`: exact Shapley points per group.
- `model_attribution.top_feature_effects`: named single-feature drivers, with their value vs the typical value.
- `model_attribution.narrative`, e.g. *"Compared with a typical pair (score 35): Experience fit lowered the score by 13.8 points; …"*.

## Limitations

- **Attributions are relative to the "typical pair" baseline.** A different baseline (e.g. a typical pair for this JD) would give different, equally valid numbers. Shapley values answer "compared with what?", and here the answer is the median training pair.
- **Linear features in groups aren't independent.** Single-feature effects ignore correlations (e.g. coverage and Jaccard overlap move together). Group-level values are the ones to trust.
- **They explain the model, not the truth.** If the model has learned something questionable (Module 6, case 4), the attribution will faithfully show it. That makes it useful for debugging, not proof of a correct decision.
