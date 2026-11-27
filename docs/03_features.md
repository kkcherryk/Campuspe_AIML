# Module 3: NLP pipeline and feature engineering

This module turns two blocks of raw text into about 36 numbers the model can learn from. It also produces an evidence ledger that later becomes the "matched skills / missing requirements" part of the output.

```
resume (PDF/text) ─► pdf_reader ─► text_clean (un-glue headers, sections, chunks)
                                        │
                     taxonomy skills · experience · education · job family
                                        │
                     MiniLM embeddings of every chunk (cached)
                                        ▼
                                  ResumeProfile ──┐
                                                  ├─► evidence ledger ─► pair features (36)
JD (text) ─► requirements parser ─► JDProfile ────┘
```

The code lives in `src/talentlens/nlp/` (parsing) and `src/talentlens/features/` (profiles, ledger, features). Tests are in `tests/test_nlp_pipeline.py` and `tests/test_extractors.py`.

## 1. Getting clean text

**PDF reading** (`nlp/pdf_reader.py`)
- PyMuPDF reads the text block by block, which keeps line breaks and reading order.
- Every failure gives a clear message instead of an empty string:
  - empty file
  - not a PDF
  - corrupted file
  - password-protected
  - more than 20 pages
  - no text at all, which usually means a scanned image (I don't do OCR, and the message says so)

**Un-gluing headers** (`nlp/text_clean.py`)
- In this dataset the line breaks were lost, so headings run straight into the text ("SummaryHighly motivated…", "SAS ExperienceBusiness Analyst").
- A heading is recognised when a known header word is followed by a colon, a line break, or a capital letter with no space ("EducationBachelor").
- "Experience in Python" is prose, not a heading. My first version got that wrong, because the `re.IGNORECASE` flag also made the capital-letter check case-insensitive. The fix is a scoped `(?-i:...)` group, and a test covers it.

| Section found | Share of train resumes |
|---|---|
| summary | 100% |
| education | 98% |
| skills | 94% |
| experience | 61% |

For job descriptions, a requirements section is found 54% of the time and a boilerplate section 29%.

**Chunks.** Text is split into bullets, sentences and list items (median: 65 per resume, 29 per JD). These are the units that get embedded and quoted as evidence.

## 2. Reading the job description (`nlp/requirements.py`)

- **Boilerplate is ignored.** That covers "About us", benefits, pay and EEO sections, plus any sentence about insurance, 401k, pay rates or equal opportunity. Otherwise a line like "we offer Excel training" would become a requirement.
- **Mandatory vs preferred.** A sentence counts as *preferred* if it's in a "preferred / nice to have" section or contains a cue like *a plus, preferred, nice to have, bonus, ideally*. Everything else is *mandatory*.
  - Most job ads don't mark requirements at all, so defaulting to mandatory is an assumption, and I state it. It's also the safer choice for a screening tool.
  - If a skill is mentioned once as mandatory and once as preferred, mandatory wins.
- **Unfamiliar requirements.** Phrases after cues like *experience with, knowledge of, proficiency in, familiarity with* that the taxonomy doesn't recognise are kept as free text. Examples from the data: *Adobe Experience Manager, JPA, Hibernate, data structures, relational databases, OOP*.
  - They're matched against the resume with embeddings, so a brand-new tool name works without changing any code.
  - Single words are only kept if they look like a named tool (capitalised, an acronym, or containing a digit). Without that rule the list filled up with verbs like "developing" and "defining".
- **Years and degree.** The years requirement is the most demanding "N+ years" (from a range, the lower bound). The degree requirement is the lowest level the JD mentions in a degree context.

## 3. Semantic matching (`nlp/semantic.py`)

I use `all-MiniLM-L6-v2` from sentence-transformers: 80 MB, runs on CPU, Apache-2.0 licence. It has three jobs:

1. **Skill fallback.** A required skill or unfamiliar phrase that the taxonomy didn't find is compared with every resume chunk.
2. **Requirement coverage.** Each JD requirement sentence is compared with every resume chunk, and the best match is kept.
3. **Document and section similarity.**

**Why the taxonomy comes first.** On short skill names, embeddings are unreliable:

| Pair | Cosine |
|---|---|
| "ML" vs "Machine Learning" | 0.37 |
| "ML" vs "cooking" | 0.27 |
| "bookkeeping" vs "cooking" | 0.32 |
| "bookkeeping" vs "accounts payable" | 0.31 |

So aliases handle the known synonyms, and embeddings only fill the gaps.

**Calibrating the threshold instead of guessing it** (`semantic.calibrate()`, training resumes only):

- *Positives:* a skill's name paired with a resume line where the taxonomy found that skill under a different wording. Example: "Machine Learning" vs a line that says "predictive modeling".
- *Negatives:* the same lines paired with skills they don't contain.
  - My first version used only easy negatives (skills from a different field). That gave a threshold of 0.32.
  - Adding **hard negatives** (same field, different skill, e.g. AWS vs Azure) raised it to about 0.51.
  - The easy-only threshold would have claimed skills candidates don't have. That's exactly the misleading output the assignment warns about.
- I pick the lowest threshold with **90% precision**. Wrongly claiming a skill is worse than missing one.
- Result: see `models/semantic_threshold.json` (numbers in §6).
- Lone lowercase words left over from skill lists ("analysis", "design") are excluded as evidence. In testing, "analysis" alone matched *Business Analysis* at 0.72.

## 4. The evidence ledger (`features/ledger.py`)

Every requirement in the JD becomes one row with a status, a method, a score and the resume text it was matched to.

| Status | Meaning | Example |
|---|---|---|
| `MATCHED` | the resume shows it | taxonomy found "ML" for *Machine Learning* (exact), or a resume line scored ≥ threshold (semantic) |
| `NOT_FOUND` | a required skill isn't shown in the resume | JD wants SQL, resume never mentions it |
| `MISSING_INFO` | the JD sets a measurable bar and the resume says nothing | 5+ years required, no years or dates in the resume |
| `CONFIRMED_MISMATCH` | the resume says something that fails the bar | 5+ years required, resume says 2 years; master's required, highest degree is a bachelor's |

This is how the system separates *missing information* from *confirmed mismatches*, as the assignment requires.

Skills are never marked as a confirmed mismatch. Resumes list what people have, not what they lack, so an absent skill means "not demonstrated", not "doesn't have it".

The ledger produces evidence and features; **it does not decide the label**. The trained model does that in Module 4.

## 5. Pair features (`features/pair_features.py`)

| Group | Features | Why |
|---|---|---|
| Skills | mandatory exact coverage, mandatory coverage (exact + semantic), preferred coverage, number of mandatory skills missing, mean semantic score over mandatory skills, unfamiliar-requirement coverage, Jaccard overlap, counts (log), "JD has no taxonomy skills" flag | ratios instead of raw counts: Module 2 showed raw counts mostly track resume length |
| Experience | candidate years, gap, years short, years over, meets flag, stated-vs-dated difference, missing flags | Module 2: raw years carry no signal but *fit* does (the "sweet spot"). The JD's raw required years are **left out on purpose** because of the required-years paradox. |
| Education | level, gap to requirement, meets flag, missing flags | weak in this data, but cheap and possibly important for CampusPe's junior roles |
| Semantic | whole-document similarity, profile similarity (summary+skills+experience vs responsibilities+requirements), head similarity, requirement coverage (mean / 25th percentile / max of best-match cosines), TF-IDF cosine | captures meaning beyond keywords. The 25th percentile measures how well the *weakest* requirements are covered. |
| Context | same job family, log lengths, number of resume sections, number of resume skills | document quality and field fit (Module 2's strongest signal) |

**Leakage rules followed:**
- No ids, names or raw words: no feature can identify a specific JD or resume.
- TF-IDF is fitted on training documents only.
- The semantic threshold is calibrated on training resumes only.
- Missing values stay as NaN with explicit `*_missing` flags. Each model pipeline in Module 4 decides how to impute, and that imputation is fitted inside cross-validation.

## 6. Results on the real data

**Semantic threshold** (`models/semantic_threshold.json`):

| | |
|---|---|
| threshold | 0.513 |
| precision | 91% |
| recall | 33% |
| hard-negative false-positive rate | 3.0% |
| median cosine: positives / easy negatives / hard negatives | 0.42 / 0.17 / 0.23 |

So the semantic fallback catches about a third of synonym cases and rarely claims a skill the candidate doesn't have. The taxonomy does most of the work.

**How much each feature moves with the label** (training split, Spearman; full table in `reports/metrics/feature_signal.json`):

![feature signal](../reports/figures/03_feature_signal.png)

| Feature | ρ | Missing |
|---|---|---|
| TF-IDF similarity | 0.26 | 0% |
| skill Jaccard | 0.23 | 0% |
| document similarity (MiniLM) | 0.22 | 0% |
| profile similarity (MiniLM) | 0.22 | 0% |
| same job family | 0.21 | 0% |
| mandatory exact coverage | 0.21 | 4% |
| mandatory semantic mean | 0.21 | 4% |
| experience meets requirement | 0.15 | 43% |
| years short of requirement | −0.14 | 43% |
| education features | ≈ 0 | |
| raw candidate years | −0.01 | |

No single feature is strong; the best reaches 0.26. That's the case for a learned model that combines many weak signals instead of one rule.

The weakest features (education, raw years) match what Module 2 found. Spearman only measures one feature at a time, though, so a feature that looks weak alone can still help in combination. The Module 4 ablation tests that properly.

**Evidence ledger, average per pair (training split):**

| | matched | not found | missing info | confirmed mismatch | mandatory coverage |
|---|---|---|---|---|---|
| Unsuitable | 3.2 | 6.2 | 0.05 | 0.26 | 0.35 |
| Partially Suitable | 4.0 | 5.6 | 0.05 | 0.13 | 0.45 |
| Suitable | 4.7 | 6.3 | 0.05 | 0.19 | 0.48 |

Unsuitable pairs have the most confirmed mismatches and the lowest coverage. But even Suitable pairs have about 6 required skills "not found": job ads list far more skills than any hire actually has. A hard rule like "must match every mandatory skill" would reject almost everyone, which is why the model learns how much coverage matters instead of following a fixed cut-off.

**Worked examples.** One pair per label, with the full ledger and features, is in `reports/examples/feature_examples.json`.

**Speed.** Building features for all 7,964 pairs took about 17 minutes on my CPU. Most of that is embedding about 50k text chunks, done once and then cached. Single-prediction latency is measured in Module 5.

## 7. Limitations

- **The rules are tuned to this data.** Section headers, cue words and the taxonomy were written with this dataset's style in mind. Unusual resume formats (tables, two columns, non-English) will parse less well.
- **Defaulting to mandatory.** Unmarked requirements count as mandatory, so some "missing mandatory" lists will be too strict.
- **Low semantic recall.** At 33%, many genuine synonyms the taxonomy doesn't know will be reported as not found. That's the price of 91% precision, and I accepted it on purpose.
- **Noisy unfamiliar terms.** Phrases like "flexible hours" or "Power" sometimes slip through as requirements.
- **Experience dates count to today.** "Present" in a date range counts up to the current year, which inflates old resumes. The stated years are preferred whenever they exist.
