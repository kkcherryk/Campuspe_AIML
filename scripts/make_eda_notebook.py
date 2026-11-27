"""Builds notebooks/02_eda.ipynb from the analysis functions (so notebook and script never drift).

Run:  .venv\\Scripts\\python.exe scripts\\make_eda_notebook.py
Then it is executed with nbconvert so all outputs are stored in the notebook.
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# TalentLens AI - Exploratory Data Analysis\n\n"
       "All analysis here uses the **training split only** (5,458 pairs, 624 resumes, 242 job descriptions). "
       "Looking at validation or test data while deciding which features to build would quietly leak information "
       "about them into the model design.\n\n"
       "The plotting and statistics live in `src/talentlens/eda/analysis.py`; this notebook calls those functions "
       "so the notebook and the saved figures in `reports/figures/` always match. Written findings: `docs/02_eda_findings.md`."),
    code("%matplotlib inline\nimport json, warnings\nwarnings.filterwarnings('ignore')\nimport pandas as pd\n"
         "from talentlens.eda import analysis as A\n\n"
         "df = A.build_pair_table('train')\n"
         "print(f'{len(df)} pairs | {df.resume_id.nunique()} resumes | {df.jd_id.nunique()} JDs')\n"
         "df[['label','n_r_skills','n_j_skills','skill_coverage','r_years','j_req_years','r_edu','j_req_edu','r_family','j_family']].head()"),
    md("## 1. What employers ask for vs what candidates offer\n"
       "Skills are extracted with our taxonomy (`data/taxonomy/skills.yaml`), counted once per unique document."),
    code("fig, s = A.fig_top_skills(df); print('Most under-supplied (JD share - resume share):', s['largest_undersupplied'])"),
    md("Job descriptions mostly ask for accounting/finance and data skills (Accounting, SQL, Excel, Python, AWS), "
       "while resumes are dominated by general office and customer-facing skills (MS Office, Sales, Customer Service). "
       "Certifications/standards like CPA and GAAP are the most under-supplied."),
    md("## 2. Skill coverage vs suitability"),
    code("fig, s = A.fig_coverage_vs_label(df); print(json.dumps({k: s[k] for k in ['spearman_coverage_vs_label','median_coverage_by_label']}, indent=1))"),
    md("Coverage rises with the label, but the effect is modest (rho about 0.22). Even with 60-100% coverage a third of "
       "pairs are Unsuitable, and 17% of zero-coverage pairs are Suitable. Keyword overlap alone cannot be the model."),
    md("## 3. Experience"),
    code("fig, s = A.fig_experience(df); print(json.dumps({k: s[k] for k in ['spearman_years_vs_label','suitable_share_by_gap']}, indent=1))"),
    md("Raw years of experience say almost nothing about the label (rho about 0). What matters is the **fit**: candidates "
       "who meet the requirement are Suitable most often, and both under- and over-qualified candidates do worse. "
       "That is a non-linear pattern, so features should encode the gap (and tree models can pick up the 'sweet spot')."),
    md("## 4. Education"),
    code("fig, s = A.fig_education(df); print(json.dumps({k: s[k] for k in ['share_meeting','chi2_p','cramers_v']}, indent=1))"),
    md("Most candidates meet the stated degree requirement and 40% of JDs don't state one, so education barely "
       "separates the classes here (not significant at 5%). It should be a feature, but not one we lean on."),
    md("## 5. Job family"),
    code("fig, s = A.fig_family(df); print(json.dumps(s['label_share_by_family_match'], indent=1)); print('Cramer V:', s['cramers_v_family_match'])"),
    md("Being in the same field is the single strongest signal we found: Unsuitable drops from 57% to 32%. "
       "Job families come from transparent keyword rules (`nlp/job_family.py`), which are coarse and sometimes wrong, "
       "so in Module 3 field relevance will also be measured with sentence embeddings."),
    md("## 6. Missing information"),
    code("fig, s = A.fig_missing(df); pd.DataFrame(s['tests']).T"),
    md("Most fields are missing at similar rates in every class, which means 'missing' is mostly not a hidden label. "
       "The exception is 'no stated years', which is more common among Suitable pairs (small effect, V about 0.07). "
       "So the model gets explicit missing-value flags instead of imputing zeros - zero years and unknown years are different things."),
    md("## 7. Misleading relationships"),
    code("fig, s = A.fig_misleading(df); print(json.dumps({k: v for k, v in s.items() if 'jds' in k or 'partial' in k}, indent=1))"),
    md("Resume length has no relationship with the label. But the JD itself does: 32 JDs are labelled Unsuitable for 90%+ "
       "of their pairs and no JD is almost always Suitable, so knowing *which* JD it is predicts a lot. "
       "That is the memorisation risk we block with JD-grouped splits."),
    code("fig, s = A.fig_required_years_paradox(df); print(s['jd_level_spearman_required_vs_mean_label'])"),
    md("Jobs that require *more* experience have *more* Suitable labels. That is backwards from common sense, and it is "
       "confounding: low-requirement JDs are mostly accounting roles that are paired with off-field, senior candidates. "
       "A model fed raw 'required years' could learn that harder jobs are easier to qualify for, so we use the gap "
       "between candidate and requirement instead, and test this behaviour explicitly in Module 9."),
    md("## 8. Correlation overview"),
    code("fig, s = A.fig_correlations(df); s['corr_with_label']"),
    md("## 9. Anomalies"),
    code("A.anomalies(df)"),
    md("Stated and dated experience disagree by 5+ years for most resumes that have both, so they are kept as separate "
       "features. Hundreds of pairs contradict simple rules (Suitable with zero skill overlap, Unsuitable with 60%+ coverage) - "
       "consistent with the label noise found in Module 1."),
]
nb.metadata["kernelspec"] = {"name": "talentlens", "display_name": "Python (talentlens)", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "02_eda.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
