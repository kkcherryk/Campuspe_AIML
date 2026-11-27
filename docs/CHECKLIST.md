# Requirements checklist

| # | Requirement | Status | Where |
|---|---|---|---|
| A1 | Find or build a dataset | done | `src/talentlens/data/download.py` (fixed versions) |
| A2 | Sources, licences, labels documented | done | `docs/01_dataset.md` |
| A3 | Assumptions, limitations, bias | done | `docs/01_dataset.md` |
| A4 | Data quality issues found and handled | done | `docs/01_dataset.md`, `reports/metrics/cleaning_report.json` |
| - | Class imbalance checked | done | `reports/metrics/label_audit.json`, `reports/figures/01_label_distribution.png` |
| - | Leakage-safe splits | done | `reports/metrics/split_report.json` |
| B | EDA with 5+ findings | to do | Module 2 |
| C | NLP and features | to do | Module 3 |
| D | Baseline + 3 models | to do | Module 4 |
| E | Evaluation and error analysis | to do | Module 6 |
| O | `predict()` with all outputs | to do | Module 5 |
| U | Basic UI | to do | UI step |
| T | Critical-thinking answers | to do | Module 10 |
| S | Repo and README | in progress | Module 10 |
