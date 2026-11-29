# Requirements checklist

| # | Requirement | Status | Where |
|---|---|---|---|
| A1 | Find or build a dataset | done | `src/talentlens/data/download.py` (fixed versions) |
| A2 | Sources, licences, labels documented | done | `docs/01_dataset.md` |
| A3 | Assumptions, limitations, bias | done | `docs/01_dataset.md` |
| A4 | Data quality issues found and handled | done | `docs/01_dataset.md`, `reports/metrics/cleaning_report.json` |
| - | Class imbalance checked | done | `reports/metrics/label_audit.json`, `reports/figures/01_label_distribution.png` |
| - | Leakage-safe splits | done | `reports/metrics/split_report.json` |
| B1 | Exploratory and statistical analysis | done | `notebooks/02_eda.ipynb`, `reports/metrics/eda_stats.json` |
| B2 | Patterns, correlations, anomalies, misleading relationships | done | `docs/02_eda_findings.md` (findings 4, 5 and anomalies) |
| B3 | At least 5 findings with charts | done | 8 findings, 9 figures in `reports/figures/02_*.png` |
| C1 | Process unstructured resumes and JDs (PDF, sections, chunks) | done | `src/talentlens/nlp/`, `docs/03_features.md` |
| C2 | Extract and engineer features (34 pair features) | done | `src/talentlens/features/pair_features.py` |
| C3 | Missing / inconsistent / unfamiliar info | done | NaN + flags, unfamiliar-requirement matching, 4-state ledger |
| C4 | Leakage prevention, feature justification | done | train-only TF-IDF and calibration; no id features; `docs/03_features.md` |
| O7 | Missing info vs confirmed mismatch | done | `src/talentlens/features/ledger.py` + tests |
| D1 | Baseline + at least 3 models compared | done | 3 baselines + LR, SVM, RF, gradient boosting; `docs/04_models.md` |
| D2 | Train, validate, tune; experiment log; justified selection | done | grouped CV, grid search, `experiments/log.csv`, fair calibrated comparison |
| D3 | Real ML (not rules / LLM) | done | label and score come from a calibrated Logistic Regression on 34 features |
| - | Semantic embeddings explored as model features | done | `models/train_emb.py`, `docs/04_models.md` (v1 vs v2; v1 without embeddings was kept) |
| E2 | Over/underfitting, generalization | done | learning curve, train-vs-CV gaps, leakage and strict-split experiments |
| E1 | Metrics beyond accuracy | done | macro-F1, per-class P/R/F1, ROC-AUC, log loss, ECE, Brier, confusion matrices (`docs/06_error_analysis.md`) |
| E3 | At least 5 incorrect / hard cases analysed | done | 12 cases in 6 patterns with root causes |
| E4 | Performance across profiles and job categories | done | slices by JD family, resume family, info availability, confidence |
| E5 | Measurable improvements | done | table in `docs/06_error_analysis.md` §5 |
| - | Unseen data: strict split + external source | done | strict 0.455; external AUC 0.58, below plain TF-IDF at 0.62 (weakness reported) |
| O1–O6, O8 | `predict()` with all outputs, score meaning documented | done | `src/talentlens/inference/predict.py`, `docs/05_prediction.md` |
| - | Edge cases (empty, invalid PDF, gibberish, short, swapped, contradictory) | done | `validate.py`, tuned on real invalid examples; 19 tests |
| - | Confidence / uncertainty | done | conformal sets, 83.9% coverage on test (target 80%) |
| - | Explainability (model-faithful) | done | exact group Shapley + faithfulness checks, `docs/07_explainability.md` |
| U1 | Basic UI: PDF upload or text, JD entry, all outputs shown | done | `ui/` (Profiloe front end) + `src/talentlens/api/app.py`; run `uvicorn talentlens.api.app:app` |
| - | Extras: rank many resumes, PDF report, history, model insights | done | `/api/rank`, `/api/report`, `/api/insights`, `src/talentlens/api/report.py` |
| - | Behaviour / generalisation tests (unseen roles, formats, invariance, monotonicity) | done | `src/talentlens/models/behaviour.py`, `docs/09_testing.md` |
| - | Works on unseen inputs without retraining | done | challenge set, strict split, external set |
| T | Critical-thinking answers (all 6, evidence-based) | done | `docs/10_critical_thinking.md` |
| - | Optional assistant (Ask Profiloe: grounded, separate from prediction, not an LLM) | done | `src/talentlens/assistant/`, `docs/08_assistant.md` |
| S1–S2 | Repo + README (setup, UI, dependencies, assumptions, limitations, AI disclosure) | done | `README.md` |
