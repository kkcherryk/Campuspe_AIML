# Module 2: what the data told me

This EDA uses only the training split: 5,458 pairs built from 624 resumes and 242 job descriptions. If I'd looked at the validation or test data while deciding on features, I'd be tuning my design to the data I'm supposed to evaluate on.

- Code: `src/talentlens/eda/analysis.py`
- Notebook with all charts: `notebooks/02_eda.ipynb`
- Figures: `reports/figures/02_*.png`
- Raw numbers: `reports/metrics/eda_stats.json`

## How I extracted things

Before any analysis I needed four basic extractors. They're deliberately simple and each one has unit tests (`tests/test_extractors.py`, 23 tests in the repo).

- **Skills:** a taxonomy of 143 skills and 451 aliases in `data/taxonomy/skills.yaml` (ML → Machine Learning, JS → JavaScript, and so on). Soft skills are tagged separately and left out of the coverage numbers.
- **Experience:** two separate signals.
  - What the candidate *says* ("7+ years of experience").
  - What their *dates* add up to (overlapping jobs merged).
  - For job descriptions: the most demanding "N+ years".
- **Education:** an ordinal level from 0 to 5, where 0 = not stated and 5 = doctorate. For a resume I take the highest level; for a job description, the lowest level it asks for.
- **Job family:** a coarse field label (Accounting & Finance, Software Engineering, …) from keyword rules. It's only used for grouping and slicing.

Checking these on real data caught several problems before they could distort the numbers:
- The alias "compensation" was turning salary lines into an HR skill.
- The alias "compliance" was tagging a third of resumes with Risk Management.
- A regex flag silently broke my rule for headers glued to the text.
- Number words like "thirteen years" were being missed.

All of these are fixed and covered by tests.

## Finding 1: being in the same field is the strongest signal

![job family](../reports/figures/02_job_family.png)

| | Unsuitable | Partially | Suitable |
|---|---|---|---|
| resume and JD in different fields | 57.1% | 21.5% | 21.4% |
| same field | 32.0% | 33.8% | 34.2% |

Chi-square p ≈ 3e-61, Cramér's V = 0.23. This is the strongest single relationship I found.

It makes sense: a sales associate applying for a data engineer role is out before anyone counts skills. My keyword-based job family is crude, though (an electrical foreman got tagged as Healthcare), so in Module 3 I'll also measure field relevance with sentence embeddings.

## Finding 2: skill overlap helps, but keyword matching alone can't do the job

![coverage](../reports/figures/02_coverage_vs_label.png)

- Median share of the JD's skills found in the resume: 14% for Unsuitable, 25% for Partially Suitable, 31% for Suitable.
- Spearman ρ = 0.22 (95% bootstrap CI 0.19–0.24).

The trend is real, but look at the extremes:
- Even with **60–100% coverage**, 33% of pairs are still Unsuitable.
- With **zero coverage**, 17% are Suitable.
- In absolute terms, 271 Unsuitable pairs cover 60%+ of the JD's skills, and 304 Suitable pairs share no taxonomy skill at all.

So a pure keyword matcher would be wrong a lot. That's why the model needs context (field, experience fit, semantic similarity) and not just counts.

## Finding 3: years of experience don't matter, but fitting the requirement does

![experience](../reports/figures/02_experience.png)

- Raw candidate years have essentially zero correlation with the label: ρ = −0.01, CI −0.04 to 0.01.
- What matters is how the candidate compares to what the job asks for:

| Experience vs requirement | Share Suitable |
|---|---|
| short by 3+ years | 23.9% |
| short by 1–3 years | 19.1% |
| meets it (0–2 years over) | **32.9%** |
| exceeds it by 3+ years | 23.0% |

This is a "sweet spot" pattern. Under-qualified *and* over-qualified candidates both do worse. A linear model on raw years can't see this, so I'll encode the gap (and whether it's met), and expect tree models to pick up the non-linearity.

Only 3,087 of 5,458 pairs have both numbers, because 42% of JDs don't state a requirement. That's why "missing" needs its own flag.

## Finding 4: a misleading relationship, where harder jobs look easier to get

![paradox](../reports/figures/02_required_years_paradox.png)

| JD requires | Unsuitable | Suitable | JDs |
|---|---|---|---|
| 1–2 years | 72.5% | 11.4% | 32 |
| 3–4 years | 64.3% | 12.4% | 46 |
| 5–6 years | 37.8% | 27.4% | 40 |
| 7+ years | 49.1% | 31.8% | 24 |

Looking at each JD once, the years it requires correlate with its average label at ρ = 0.58 (CI 0.45–0.69, 142 JDs). Taken at face value: the more experience a job demands, the more candidates are suitable for it. That's obviously backwards.

The explanation is confounding:
- The low-requirement jobs are mostly accounting roles (median 3 years required).
- Those get paired with a lot of off-field candidates, so they end up with low average labels.
- Data/analytics and project roles ask for about 5 years and get much better labels.
- On top of that, the candidate pool is senior (median 12 years by dates), so senior JDs match the pool better.

Why this matters: if I fed the model the raw "required years", it could learn that a job asking for 10 years is *easier* to be suitable for. That would rate a fresher highly for a senior role. So:
- I'll use the gap between candidate and requirement instead.
- In Module 9 I'll add a test that raising the requirement must never raise the score.

## Finding 5: the label depends a lot on which JD it is

![misleading](../reports/figures/02_misleading_correlations.png)

- Of the 224 JDs with at least 5 pairs, **32 are labelled Unsuitable 90%+ of the time**. None are Unsuitable 10% of the time or less.
- In Module 1 I found that guessing each pair's label from its JD's usual label is right about 63% of the time.

Both point the same way: a model that's allowed to see the same JD in training and testing can lean on "which JD is this" instead of actually comparing resume and job. This is the clearest evidence for using JD-grouped splits, and part of my answer to "how would you check a 98% accuracy claim".

The same chart shows something that is *not* a signal: resume length has no relationship with the label (ρ = 0.01). The number of skills on a resume correlates with its length (ρ = 0.27), and only weakly with the label (ρ = 0.06). Raw skill counts are mostly a length effect, which is why I use coverage ratios instead.

## Finding 6: education barely separates the classes here

![education](../reports/figures/02_education.png)

- 41.5% of resumes show a master's as the highest level, and 34% a bachelor's. 8.5% state nothing I can detect.
- 40.5% of JDs don't state a degree; 56.6% ask for a bachelor's.
- When both sides state education (2,896 pairs), 86% of candidates meet the requirement.
- Meeting it changes the label mix only a little: Unsuitable 49.7% vs 55.4% for those below. That's not significant (chi-square p = 0.11, V = 0.04).

So education stays in the model as a feature, but I don't expect it to carry much weight on this data. The real effect could be different on CampusPe's data, especially for fresher roles where the degree is often the main requirement.

## Finding 7: missing information is mostly random, with one exception

![missing](../reports/figures/02_missing_info.png)

For most fields the missing rate is the same in every class: no education, no dates, no degree requirement, no years requirement. That's good, because it means "missing" isn't secretly encoding the label.

The exception: resumes with **no explicit "N years of experience" claim** are slightly more common among Suitable pairs (68.8% vs 60.4% for Unsuitable; p = 3e-7, but a small effect, V = 0.07).

I'll give the model explicit "not stated" flags rather than filling in zeros. A resume that doesn't mention years is not the same as a candidate with zero years. Keeping them separate is also what lets `predict()` report *missing information* separately from a *confirmed mismatch*.

## Finding 8: what employers want vs what candidates have

![skills](../reports/figures/02_top_skills.png)

- **Most requested in JDs:** Accounting (37.6% of JDs), SQL (25.2%), Excel (22.3%), Agile (19.8%), Python (18.6%).
- **Most common on resumes:** MS Office (48.9%), Excel (42.1%), Sales (39.1%), Customer Service (35.6%), SQL (34.9%).
- **Biggest gaps** (share of JDs minus share of resumes): CPA (+9.3 points), GAAP (+6.0), AWS (+5.4).

The resume pool leans toward general office and customer-facing work, while the jobs lean toward accounting and technical roles. That mismatch is part of why half the labels are Unsuitable.

## Anomalies worth knowing about

- In 149 of the 236 resumes with both experience signals, the stated years and the dated years differ by 5+ years. Explicit claims tend to be skill-specific ("5 years of SAS"); dates cover the whole career. Part of the gap is also an artefact: "Present" counts up to today (2026), while the dataset was collected in 2024. So I keep them as two separate features rather than merging them.
- 8 resumes add up to 30+ years.
- 102 Suitable pairs fall 3+ years short of the requirement.

Together with the pairs that contradict simple skill rules (Finding 2), this matches the 20–25% label noise I estimated in Module 1.

## What changes in my plan because of this

| Finding | What I'll do in Modules 3 and 4 |
|---|---|
| Same field matters most | add field relevance from embeddings, not just keyword families |
| Keyword overlap is weak | combine exact, fuzzy and semantic skill matching; use coverage ratios, not counts |
| Experience "sweet spot" | features for the gap, under/over-qualified flags, missing flags; try tree models |
| Required-years paradox | don't use raw required years alone; test that a higher requirement never raises the score |
| JD identity predicts labels | keep JD-grouped splits; report the random-split vs grouped-split gap |
| Education weak here | keep it, don't hand-weight it; let the model decide |
| Missing ≠ zero | explicit "not stated" flags everywhere |

## Limitations of this analysis

- **The extractors are rule-based.** They miss things and occasionally mis-tag (job family especially), so every number here inherits some measurement error.
- **The counts aren't independent.** Pairs share resumes and JDs, so p-values computed at pair level look more significant than they really are. That's why I lean on effect sizes and on the JD-level correlation in Finding 4.
- **The data skews to US tech and finance roles.** None of these patterns are guaranteed to hold for CampusPe's candidates, who are likely more junior.
