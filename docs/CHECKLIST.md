# Requirements checklist

✅ done · 🟡 partial · ☐ to do

| # | Requirement | Status | Evidence |
|---|---|---|---|
| A1 | Source / generate dataset | ✅ | `src/talentlens/data/download.py`, pinned revisions |
| A2 | Sources, licences, ground-truth labels documented | ✅ | `docs/01_dataset.md` §1–2 |
| A3 | Assumptions, limitations, biases | ✅ | `docs/01_dataset.md` §8–9 |
| A4 | Data-quality issues found and handled | ✅ | `docs/01_dataset.md` §3–4, `cleaning_report.json` |
| — | Class imbalance analysed | ✅ | `label_audit.json`, `01_label_distribution.png` |
| — | Leakage-safe splits | ✅ | `split_report.json` (0 JD overlap; strict: 0/0) |
| B1–B3 | EDA, ≥5 findings + figures | ☐ | Module 2 |
| C1–C4 | NLP + features | ☐ | Module 3 |
| D1–D3 | Baseline + ≥3 models | ☐ | Module 4 |
| E1–E5 | Evaluation + error analysis | ☐ | Module 6 |
| O1–O8 | `predict()` outputs | ☐ | Module 5 |
| U1 | Basic UI | ☐ | UI step |
| T1 | Critical-thinking answers | ☐ | Module 10 |
| S1–S2 | Repo + README | 🟡 | repo initialised, README in Module 10 |
