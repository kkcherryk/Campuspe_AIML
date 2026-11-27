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
| C2 | Extract and engineer features (36 pair features) | done | `src/talentlens/features/pair_features.py` |
| C3 | Missing / inconsistent / unfamiliar info | done | NaN + flags, unfamiliar-requirement matching, 4-state ledger |
| C4 | Leakage prevention, feature justification | done | train-only TF-IDF and calibration; no id features; `docs/03_features.md` |
| O7 | Missing info vs confirmed mismatch | done | `src/talentlens/features/ledger.py` + tests |
| D1 | Baseline + at least 3 models compared | done | 3 baselines + LR, SVM, RF, gradient boosting; `docs/04_models.md` |
| D2 | Train, validate, tune; experiment log; justified selection | done | grouped CV, grid search, `experiments/log.csv`, fair calibrated comparison |
| D3 | Real ML (not rules / LLM) | done | label and score come from the calibrated SVM (v2: features + embedding interactions) |
| - | Semantic embeddings explored as model features | done | `models/train_emb.py`, `docs/04_models.md` (v1 vs v2, disclosed decision) |
| E2 | Over/underfitting, generalization | done | learning curve, train-vs-CV gaps, leakage and strict-split experiments |
| E | Evaluation and error analysis | to do | Module 6 |
| O | `predict()` with all outputs | to do | Module 5 |
| U | Basic UI | to do | UI step |
| T | Critical-thinking answers | to do | Module 10 |
| S | Repo and README | in progress | Module 10 |
