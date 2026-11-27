# Module 1: dataset research and preparation

All the numbers here come from the JSON reports the scripts write to `reports/metrics/`. To rebuild everything from scratch:

```
.\scripts\run_module1.ps1
```

## Where the data comes from

| Role | Dataset | Size | Labels | Licence | Version |
|---|---|---|---|---|---|
| Main (train, validation, test) | [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) | 8,000 pairs | No Fit / Potential Fit / Good Fit | not stated | commit `08978e2` |
| External test only | [netsol/resume-score-details](https://huggingface.co/datasets/netsol/resume-score-details) | 1,031 JSON files | match or mismatch, plus a GPT-4o score out of 10 | Creative Commons (variant not stated) | commit `f2b4938` |

**Why these two:**
- The main dataset is the most used public set I could find whose labels line up with CampusPe's three classes.
- The external one was made differently: the job descriptions were written by GPT-4o, and the resumes come from a different job market. That makes it a fair test of whether the model works on data that looks nothing like its training set.

**Licence note:** the main dataset doesn't state a licence. I'm only using it for this assignment, for research and evaluation. I'm not redistributing it: `data/` is not committed, and the download script fetches it at a fixed version. For real use you'd want properly licensed data, or CampusPe's own.

**Datasets I looked at and skipped:**
- Resume-only category datasets (like the Kaggle 24-category one) have no pair labels.
- A few "job-resume matching" sets are tiny or synthetic, and don't explain how their labels were made.
- `batuhanmtl/job_resume_fit` builds its labels from string matching. Training on that would just teach the model to copy a rule.

## Labels

| Original | Our label | y |
|---|---|---|
| No Fit | Unsuitable | 0 |
| Potential Fit | Partially Suitable | 1 |
| Good Fit | Suitable | 2 |

I take the labels as they are and don't change any of them. I don't know how they were annotated, so the right move is to audit them (below) and report what I find. Relabelling to get better accuracy would be fabricating ground truth.

## Cleaning (`src/talentlens/data/clean.py`)

| Step | What happens | Rows affected |
|---|---|---|
| Load | merge train.csv and test.csv, remember the original split | 8,000 |
| Normalise | unicode cleanup, remove control characters, tidy whitespace. Case and punctuation are kept on purpose, because skills like C++, C# and .NET need them. | all |
| Contact details | emails, phone numbers and URLs in resumes replaced with placeholders | 41 resumes had an email |
| Too short | resumes under 200 characters or JDs under 100 removed | 23 JDs |
| Contradicting labels | same resume and JD with two different labels: all copies removed, since we can't know which is right | 6 pairs (12 rows) |
| Exact duplicates | same pair, same label: keep one | 1 row |
| Result | | 7,964 pairs |

I also gave every document a group id. Identical texts share an id, and near-identical ones (over 95% similar on character n-grams) are merged. That leaves:
- 346 job description groups (from 350 unique texts)
- 615 resume groups (from 641 unique texts)

## Data quality problems I found

1. **Documents are reused a lot.** 7,964 pairs come from just 346 job descriptions and 615 resumes. An average job description shows up 23 times, and one shows up 111 times.
2. **The dataset's own train/test split leaks.** 1,758 of its 1,759 test rows use a resume that is also in the training file, and 34 reuse a training job description. Any result reported on that split partly measures memory, not matching.
3. **Section headings are glued to the text,** e.g. "SummaryHighly motivated..." and "SkillsBudget forecasting...". The line breaks were lost when the resumes were collected. I'll split these back apart in Module 3.
4. **Recruiter boilerplate inside job descriptions,** e.g. "Hi, my name is ... and I'm a recruiter at ...". It's noise for matching and gets filtered in Module 3.
5. **Lengths vary a lot.** Resumes run from about 2,300 to 12,400 characters (5th to 95th percentile, median 5,100). Job descriptions run from about 470 to 6,000 (median 2,400). So raw counts like "number of skills" partly just measure length, and the features need to be normalised.

## Checking the labels (`src/talentlens/data/label_audit.py`)

**Class balance.**

| Class | Pairs | Share |
|---|---|---|
| Unsuitable | 3,987 | 50% |
| Partially Suitable | 1,981 | 25% |
| Suitable | 1,996 | 25% |

That's a moderate 2:1 imbalance. I'll handle it with:
- stratified splits
- balanced class weights
- macro-F1 as the main metric

Accuracy alone would be misleading: always predicting "Unsuitable" already gets 50% accuracy, but only about 0.22 macro-F1.

**Do the labels make sense?** As an independent check, I measured plain TF-IDF word-overlap similarity between each resume and its job description. The TF-IDF vocabulary was fitted on training data only.
- Average similarity goes up steadily with the label: 0.051 for Unsuitable, 0.061 for Partially Suitable, 0.068 for Suitable.
- Spearman correlation is 0.23. A Kruskal–Wallis test gives p ≈ 7e-92.

So the labels clearly carry real signal; they aren't random. But it's weak. 28% of Suitable pairs are less similar than a typical Unsuitable pair. Word overlap alone won't be enough, which is why I'm building proper skill, experience and education features and using embeddings.

**Reading samples by hand.** I read 30 random pairs, 10 per class, with help from an AI assistant (see the AI usage note in the README). I only looked at the first few hundred characters of each, so treat this as a rough estimate.

| Class | Looks right | Can't tell from the excerpt | Looks wrong |
|---|---|---|---|
| Unsuitable | 8 | 1 | 1 |
| Partially Suitable | 7 | 1 | 2 |
| Suitable | 3 | 3 | 4 |

Examples of "Suitable" labels that look wrong:
- an administrative assistant matched to a Principal Data Engineer role
- a statistical modeller matched to a job asking for 10+ years of Salesforce

My rough estimate is that 20–25% of labels are noisy, mostly in the Suitable class. What that means:
- there's a ceiling on the accuracy anyone can honestly reach on this data
- telling Suitable apart from Partially Suitable will be the hardest part
- calibrated probabilities are more useful here than hard labels
- it's a limitation I'll state clearly rather than hide

**How far can memorising get you?**
- Guessing each pair's label as "whatever label this job description usually gets" is right 62.9% of the time.
- Doing the same with the resume is right 56.0% of the time.

So a model that sees the same documents in training and testing can score well without really comparing the two. That's exactly how you end up with an impressive but misleading accuracy number. I'll measure this directly in Module 4.

## Splits (`src/talentlens/data/split.py`)

I hoped to split so that no resume and no job description appears on both sides. But when I linked every resume to every job it's paired with, everything formed one big connected group, so that isn't possible without throwing data away. I ended up with three split columns:

| Column | How | Sizes | Overlap check | Used for |
|---|---|---|---|---|
| `split` | grouped by job description (20% test, 15% validation), class balance kept | 5,458 / 907 / 1,599 | 0 test JDs seen in training. Most test resumes were seen (1,582 of 1,599). | choosing models, main results |
| `split_strict` | hold out 25% of job descriptions and 25% of resumes; test uses only held-out ones, mixed rows dropped | 4,266 train / 566 test (3,132 dropped) | 0 test JDs and 0 test resumes seen in training | final check that mirrors CampusPe's hidden test |
| `split_random` | ordinary random split, same sizes | about the same | 1,591 of 1,599 test rows share a JD with training | only for the leakage experiment |

The main split keeps the class mix almost identical in train, validation and test (about 50 / 25 / 25). The strict test set has slightly more Partially Suitable (29% vs 24%) and fewer Suitable (22% vs 27%) than its training set. That's a side effect of holding out whole groups, and I'll mention it next to the results.

## External test set (`src/talentlens/data/external.py`)

| | Count |
|---|---|
| Files | 1,031 (none unreadable) |
| Usable pairs | 622: 464 match, 158 mismatch. I removed 34 that the source itself marked invalid, plus duplicates. |
| Invalid / gibberish examples | 177, kept to test input validation later |

**What I use as ground truth:**
- "Match" means the job description was written for that resume; "mismatch" means a random job description was paired with it. That's known from how the data was built, so it's reliable. I use it as a yes/no check: does our score rank matches above mismatches?
- GPT-4o's score (6.18 average for matches vs 4.82 for mismatches) is only used to check whether our scores rank pairs in the same order.

I don't turn the GPT scores into three classes with my own cutoffs. That would be inventing labels.

This dataset also contains real names, emails and phone numbers. I redact contact details and never commit this data.

## Assumptions

1. The main labels reflect a recruiter-style judgement based only on the two texts.
2. "Potential Fit" means some requirements are met and some aren't.
3. Contact details tell you nothing about suitability, so removing them loses nothing.
4. Texts that are over 95% similar are the same document.

## Limitations and possible bias

- **Label noise**, estimated above, limits how accurate the model can be, especially for "Suitable".
- **Mostly US tech, finance and accounting jobs.** Non-tech roles, freshers and non-US resumes are under-represented. I'll report results by category so this is visible.
- **Few unique documents** (346 jobs, 615 resumes). The data is smaller than 7,964 rows suggests, so results will have wide error bars.
- **Unknown labelling process.** If the labels came from an LLM, the model may pick up that LLM's habits.
- **Possible demographic bias.** Resumes can contain names and other personal details. Names aren't used as features and contact details are removed. In Module 9 I'll test that changing only the name doesn't change the prediction.
- **The external set was written by an LLM,** so its style differs from real job ads. That makes it a useful stress test, but it isn't ground truth from real hiring decisions.
- **The main dataset has no licence.**
