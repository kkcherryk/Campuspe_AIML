"""Module 2 - exploratory data analysis.

Run everything:  python -m talentlens.eda.analysis
Outputs: reports/figures/02_*.png, reports/metrics/eda_stats.json

Only the TRAIN split is analysed. Looking at validation/test data while deciding which
features to build would leak information about them into our design choices.

Each `fig_*` function returns (matplotlib figure, dict of statistics) so the notebook can
show them with commentary and `main()` can save them all.
"""
from __future__ import annotations

import json
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu, spearmanr

from talentlens.config import load_config, path
from talentlens.nlp.education import LEVELS, jd_required_level, resume_level
from talentlens.nlp.experience import dated_years, required_years, stated_years
from talentlens.nlp.job_family import job_family
from talentlens.nlp.taxonomy import get_matcher

ORDER = load_config()["labels"]["order"]
PAL = {"Unsuitable": "#d1495b", "Partially Suitable": "#edae49", "Suitable": "#00798c"}
SEED = load_config()["seed"]
sns.set_theme(style="whitegrid", font_scale=0.9)


# --------------------------------------------------------------------------- data
def build_pair_table(split: str = "train") -> pd.DataFrame:
    """One row per (resume, JD) pair with simple, interpretable EDA variables."""
    cache = path("processed") / f"eda_pairs_{split}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    df = pd.read_parquet(path("processed") / "pairs_split.parquet")
    df = df[df["split"] == split].copy()
    m = get_matcher()

    def hard_skills(text: str) -> set[str]:
        return {s for s in m.extract(text) if m.category(s) != "soft"}

    r_docs = df.drop_duplicates("resume_id").set_index("resume_id")["resume"]
    j_docs = df.drop_duplicates("jd_id").set_index("jd_id")["jd"]
    r_info = pd.DataFrame({
        "r_skills": r_docs.map(hard_skills),
        "r_stated_years": r_docs.map(stated_years),
        "r_dated_years": r_docs.map(dated_years),
        "r_edu": r_docs.map(resume_level),
        "r_family": r_docs.map(job_family),
        "r_chars": r_docs.str.len(),
    })
    j_info = pd.DataFrame({
        "j_skills": j_docs.map(hard_skills),
        "j_req_years": j_docs.map(required_years),
        "j_req_edu": j_docs.map(jd_required_level),
        "j_family": j_docs.map(job_family),
        "j_chars": j_docs.str.len(),
    })
    df = df.join(r_info, on="resume_id").join(j_info, on="jd_id")

    df["n_r_skills"] = df["r_skills"].map(len)
    df["n_j_skills"] = df["j_skills"].map(len)
    df["n_overlap"] = [len(a & b) for a, b in zip(df["r_skills"], df["j_skills"])]
    df["skill_coverage"] = np.where(df["n_j_skills"] > 0, df["n_overlap"] / df["n_j_skills"].clip(lower=1), np.nan)
    # experience: prefer the candidate's own claim, fall back to dated employment history
    df["r_years"] = df["r_stated_years"].fillna(df["r_dated_years"])
    df["exp_gap"] = df["r_years"] - df["j_req_years"]
    df["edu_known_both"] = (df["r_edu"] > 0) & (df["j_req_edu"] > 0)
    df["edu_meets"] = np.where(df["edu_known_both"], (df["r_edu"] >= df["j_req_edu"]).astype(float), np.nan)
    df["family_match"] = (df["r_family"] == df["j_family"]) & (df["r_family"] != "Other")

    out = df.drop(columns=["resume", "jd"]).copy()
    out["r_skills"] = out["r_skills"].map(sorted)
    out["j_skills"] = out["j_skills"].map(sorted)
    out.to_parquet(cache, index=False)
    return out


def _ci_spearman(x: pd.Series, y: pd.Series, n_boot: int = 500) -> dict:
    """Spearman rho with a bootstrap 95% CI (rows with NaN dropped)."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    rho, p = spearmanr(d.x, d.y)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(n_boot):
        s = d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))
        boots.append(spearmanr(s.x, s.y)[0])
    return {"rho": round(float(rho), 3), "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
            "p_value": float(p), "n": int(len(d))}


def _cramers_v(table: pd.DataFrame) -> float:
    chi2 = chi2_contingency(table)[0]
    n = table.values.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def _label_share(df: pd.DataFrame, by: str) -> pd.DataFrame:
    return df.groupby(by, observed=True)["label"].value_counts(normalize=True).unstack()[ORDER]


# --------------------------------------------------------------------------- figures
def fig_top_skills(df: pd.DataFrame, k: int = 20):
    """F1: what employers ask for vs what candidates offer (unique documents)."""
    j = Counter(s for sk in df.drop_duplicates("jd_id")["j_skills"] for s in sk)
    r = Counter(s for sk in df.drop_duplicates("resume_id")["r_skills"] for s in sk)
    n_j, n_r = df["jd_id"].nunique(), df["resume_id"].nunique()
    jt = pd.Series({s: c / n_j for s, c in j.most_common(k)})
    rt = pd.Series({s: c / n_r for s, c in r.most_common(k)})
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    jt[::-1].plot.barh(ax=ax[0], color="#30638e")
    ax[0].set_title(f"Most demanded skills (share of {n_j} JDs)")
    rt[::-1].plot.barh(ax=ax[1], color="#00798c")
    ax[1].set_title(f"Most common candidate skills (share of {n_r} resumes)")
    for a in ax:
        a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    plt.tight_layout()
    # demand/supply gap for skills that are common in JDs
    gap = {s: round(j[s] / n_j - r.get(s, 0) / n_r, 3) for s, _ in j.most_common(40)}
    stats = {"top_jd_skills": jt.round(3).to_dict(), "top_resume_skills": rt.round(3).to_dict(),
             "largest_undersupplied": dict(sorted(gap.items(), key=lambda x: -x[1])[:8]),
             "jds_with_no_taxonomy_skill": round(float((df.drop_duplicates("jd_id")["n_j_skills"] == 0).mean()), 4)}
    return fig, stats


def fig_coverage_vs_label(df: pd.DataFrame):
    """F2: does skill coverage separate the classes?"""
    d = df[df.n_j_skills > 0].copy()
    d["cov_bin"] = pd.cut(d["skill_coverage"], [-0.01, 0, 0.2, 0.4, 0.6, 1.0], labels=["0", "0-20%", "20-40%", "40-60%", "60-100%"])
    share = _label_share(d, "cov_bin")
    counts = d["cov_bin"].value_counts().reindex(share.index)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.boxplot(data=d, x="label", y="skill_coverage", order=ORDER, hue="label", palette=PAL, ax=ax[0], legend=False, showfliers=False)
    ax[0].set_title("Share of JD skills found in resume, by label")
    ax[0].set_xlabel("")
    share.plot.bar(stacked=True, color=[PAL[c] for c in ORDER], ax=ax[1], rot=0)
    for i, n in enumerate(counts):
        ax[1].text(i, 1.01, f"n={n}", ha="center", fontsize=8)
    ax[1].set_title("Label mix by skill-coverage bin")
    ax[1].set_xlabel("JD skills covered")
    ax[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    stats = {"spearman_coverage_vs_label": _ci_spearman(d["skill_coverage"], d["y"]),
             "median_coverage_by_label": d.groupby("label")["skill_coverage"].median().reindex(ORDER).round(3).to_dict(),
             "suitable_share_by_bin": share["Suitable"].round(3).to_dict(),
             "unsuitable_share_by_bin": share["Unsuitable"].round(3).to_dict(),
             "kruskal_p": float(kruskal(*[d.loc[d.label == c, "skill_coverage"] for c in ORDER]).pvalue)}
    return fig, stats


def fig_experience(df: pd.DataFrame):
    """F3: experience distributions and whether meeting the requirement matters."""
    r = df.drop_duplicates("resume_id")
    j = df.drop_duplicates("jd_id")
    d = df.dropna(subset=["exp_gap"]).copy()
    d["gap_bin"] = pd.cut(d["exp_gap"], [-100, -3, -0.5, 2.5, 100], labels=["short by 3+ yrs", "short by 1-3", "meets (0-2 over)", "exceeds by 3+"])
    share = _label_share(d, "gap_bin")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(r["r_years"].dropna().clip(upper=40), bins=20, color="#00798c", alpha=0.8, label="candidate years")
    ax[0].hist(j["j_req_years"].dropna(), bins=12, color="#30638e", alpha=0.7, label="JD required years")
    ax[0].set_title("Years of experience")
    ax[0].legend()
    sns.boxplot(data=df, x="label", y="r_years", order=ORDER, hue="label", palette=PAL, ax=ax[1], legend=False, showfliers=False)
    ax[1].set_title("Candidate years by label")
    ax[1].set_xlabel("")
    share.plot.bar(stacked=True, color=[PAL[c] for c in ORDER], ax=ax[2], rot=15)
    ax[2].set_title(f"Label mix by experience gap (n={len(d)})")
    ax[2].legend(fontsize=7, loc="lower right")
    ax[2].set_xlabel("")
    plt.tight_layout()
    stats = {"resume_years_median": float(r["r_years"].median()), "jd_required_median": float(j["j_req_years"].median()),
             "spearman_years_vs_label": _ci_spearman(df["r_years"], df["y"]),
             "spearman_gap_vs_label": _ci_spearman(d["exp_gap"], d["y"]),
             "suitable_share_by_gap": share["Suitable"].round(3).to_dict(),
             "n_pairs_with_gap": int(len(d))}
    return fig, stats


def fig_education(df: pd.DataFrame):
    """F4: education levels and requirement satisfaction."""
    r = df.drop_duplicates("resume_id")
    j = df.drop_duplicates("jd_id")
    rc = r["r_edu"].map(LEVELS).value_counts(normalize=True)
    jc = j["j_req_edu"].map(LEVELS).value_counts(normalize=True)
    order = [LEVELS[i] for i in range(6)]
    tab = pd.DataFrame({"resumes (highest level)": rc, "JDs (required level)": jc}).reindex(order).fillna(0)
    d = df[df["edu_known_both"]].copy()
    d["meets"] = d["edu_meets"].map({1.0: "meets requirement", 0.0: "below requirement"})
    share = _label_share(d, "meets")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    tab.plot.bar(ax=ax[0], color=["#00798c", "#30638e"], rot=20)
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax[0].set_title("Education level")
    share.plot.bar(stacked=True, color=[PAL[c] for c in ORDER], ax=ax[1], rot=0)
    ax[1].set_title(f"Label mix when both sides state education (n={len(d)})")
    ax[1].legend(fontsize=8, loc="lower right")
    ax[1].set_xlabel("")
    plt.tight_layout()
    ct = pd.crosstab(d["meets"], d["label"]) if len(d) else pd.DataFrame()
    stats = {"resume_level_share": rc.round(3).to_dict(), "jd_required_share": jc.round(3).to_dict(),
             "pairs_with_both_known": int(len(d)), "share_meeting": round(float(d["edu_meets"].mean()), 3) if len(d) else None,
             "label_share_by_meets": share.round(3).to_dict("index"),
             "chi2_p": float(chi2_contingency(ct)[1]) if ct.shape == (2, 3) else None,
             "cramers_v": round(_cramers_v(ct), 3) if ct.shape == (2, 3) else None}
    return fig, stats


def fig_family(df: pd.DataFrame):
    """F5: job categories, and how much simply being in the same field matters."""
    jf = df.drop_duplicates("jd_id")["j_family"].value_counts()
    rf = df.drop_duplicates("resume_id")["r_family"].value_counts()
    share = _label_share(df.assign(match=df["family_match"].map({True: "same field", False: "different field"})), "match")
    ct = pd.crosstab(df["family_match"], df["label"])
    fam_share = _label_share(df, "j_family").loc[jf.index]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.2, 1.4, 0.8]})
    pd.DataFrame({"JDs": jf, "resumes": rf}).fillna(0).sort_values("JDs").plot.barh(ax=ax[0], color=["#30638e", "#00798c"])
    ax[0].set_title("Job family (unique documents)")
    fam_share.plot.barh(stacked=True, color=[PAL[c] for c in ORDER], ax=ax[1], legend=False)
    ax[1].set_title("Label mix by JD family")
    ax[1].set_ylabel("")
    share.plot.bar(stacked=True, color=[PAL[c] for c in ORDER], ax=ax[2], rot=0)
    ax[2].set_title("Resume and JD in same field?")
    ax[2].legend(fontsize=7, loc="lower right")
    ax[2].set_xlabel("")
    plt.tight_layout()
    stats = {"jd_family_counts": jf.to_dict(), "resume_family_counts": rf.to_dict(),
             "label_share_by_family_match": share.round(3).to_dict("index"),
             "cramers_v_family_match": round(_cramers_v(ct), 3), "chi2_p": float(chi2_contingency(ct)[1]),
             "suitable_share_by_jd_family": fam_share["Suitable"].round(3).to_dict()}
    return fig, stats


def fig_missing(df: pd.DataFrame):
    """F6: what information is missing, and is 'missing' itself related to the label?"""
    flags = pd.DataFrame({
        "resume: no stated years": df["r_stated_years"].isna(),
        "resume: no dated jobs": df["r_dated_years"].isna(),
        "resume: no education": df["r_edu"] == 0,
        "JD: no years required": df["j_req_years"].isna(),
        "JD: no degree required": df["j_req_edu"] == 0,
        "JD: no taxonomy skills": df["n_j_skills"] == 0,
        "label": df["label"],
    })
    rate = flags.groupby("label").mean().T[ORDER]
    overall = flags.drop(columns="label").mean()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.heatmap(rate, annot=True, fmt=".0%", cmap="Blues", cbar=False, ax=ax)
    ax.set_title("How often each piece of information is missing, by label")
    plt.tight_layout()
    tests = {}
    for col in flags.columns[:-1]:
        ct = pd.crosstab(flags[col], flags["label"])
        if ct.shape == (2, 3):
            tests[col] = {"overall_missing": round(float(overall[col]), 3), "chi2_p": float(chi2_contingency(ct)[1]),
                          "cramers_v": round(_cramers_v(ct), 3)}
    return fig, {"missing_rate_by_label": rate.round(3).to_dict("index"), "tests": tests}


def fig_misleading(df: pd.DataFrame):
    """F7: correlations that look useful but are partly artefacts (length, JD identity)."""
    rho_len = _ci_spearman(df["r_chars"], df["y"])
    rho_nsk = _ci_spearman(df["n_r_skills"], df["y"])
    rho_len_nsk = _ci_spearman(df["r_chars"], df["n_r_skills"])
    # partial Spearman of n_r_skills ~ y controlling for length (rank-residual method)
    rk = df[["n_r_skills", "y", "r_chars"]].rank()
    res = lambda a: rk[a] - np.polyval(np.polyfit(rk["r_chars"], rk[a], 1), rk["r_chars"])
    partial = float(np.corrcoef(res("n_r_skills"), res("y"))[0, 1])
    # JD identity: how lopsided is each JD's label distribution?
    per_jd = df.groupby("jd_id").agg(n=("y", "size"), unsuit=("y", lambda s: (s == 0).mean()))
    per_jd = per_jd[per_jd.n >= 5]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    d = df.copy()
    d["len_q"] = pd.qcut(d["r_chars"], 5, labels=["shortest", "Q2", "Q3", "Q4", "longest"])
    _label_share(d, "len_q").plot.bar(stacked=True, color=[PAL[c] for c in ORDER], ax=ax[0], rot=0)
    ax[0].set_title(f"Label mix by resume length (rho={rho_len['rho']})")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].set_xlabel("resume length quintile")
    ax[1].hist(per_jd["unsuit"], bins=20, color="#d1495b")
    ax[1].set_title(f"Share of 'Unsuitable' per JD ({len(per_jd)} JDs with 5+ pairs)")
    ax[1].set_xlabel("share of the JD's pairs labelled Unsuitable")
    plt.tight_layout()
    stats = {"spearman_resume_length_vs_label": rho_len, "spearman_n_resume_skills_vs_label": rho_nsk,
             "spearman_length_vs_n_skills": rho_len_nsk,
             "partial_rho_n_skills_vs_label_given_length": round(partial, 3),
             "jds_almost_always_unsuitable_(>=90%)": int((per_jd.unsuit >= 0.9).sum()),
             "jds_almost_never_unsuitable_(<=10%)": int((per_jd.unsuit <= 0.1).sum()),
             "jds_considered": int(len(per_jd))}
    return fig, stats


def fig_required_years_paradox(df: pd.DataFrame):
    """F9: harder jobs look EASIER to qualify for - a confounded relationship."""
    d = df.dropna(subset=["j_req_years"]).copy()
    d["req_bin"] = pd.cut(d["j_req_years"], [0, 2, 4, 6, 25], labels=["1-2 yrs", "3-4 yrs", "5-6 yrs", "7+ yrs"])
    share = _label_share(d, "req_bin")
    meta = d.groupby("req_bin", observed=True).agg(pairs=("y", "size"), jds=("jd_id", "nunique"))
    jd = d.groupby("jd_id").agg(req=("j_req_years", "first"), mean_y=("y", "mean"), fam=("j_family", "first"))
    fam = jd.groupby("fam").agg(median_req=("req", "median"), mean_label=("mean_y", "mean"), n_jds=("req", "size"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    share.plot.bar(stacked=True, color=[PAL[c] for c in ORDER], ax=ax[0], rot=0)
    for i, (p, j) in enumerate(zip(meta.pairs, meta.jds)):
        ax[0].text(i, 1.01, f"{j} JDs", ha="center", fontsize=8)
    ax[0].set_title("Label mix by years the JD requires")
    ax[0].set_xlabel("")
    ax[0].legend(fontsize=7, loc="lower right")
    big = fam[fam.n_jds >= 5]
    ax[1].scatter(big.median_req, big.mean_label, s=big.n_jds * 6, color="#30638e", alpha=0.7)
    for name, r in big.iterrows():
        ax[1].annotate(name, (r.median_req, r.mean_label), fontsize=8, xytext=(5, 3), textcoords="offset points")
    ax[1].set_xlabel("median years required by JDs in the family")
    ax[1].set_ylabel("mean label (0=Unsuitable, 2=Suitable)")
    ax[1].set_title("Job family explains much of it (bubble = #JDs)")
    plt.tight_layout()
    stats = {"label_share_by_required_years": share.round(3).to_dict("index"), "pairs_and_jds_per_bin": meta.to_dict("index"),
             "jd_level_spearman_required_vs_mean_label": _ci_spearman(jd["req"], jd["mean_y"]),
             "by_family": fam.round(2).to_dict("index")}
    return fig, stats


def fig_correlations(df: pd.DataFrame):
    """F8: Spearman correlation matrix of the candidate features + label."""
    cols = {"y": "label (ordinal)", "skill_coverage": "skill coverage", "n_overlap": "skills overlapping",
            "n_r_skills": "resume skills", "n_j_skills": "JD skills", "r_years": "candidate years",
            "j_req_years": "required years", "exp_gap": "experience gap", "r_edu": "resume edu level",
            "j_req_edu": "required edu", "family_match": "same field", "r_chars": "resume length"}
    c = df[list(cols)].astype(float).rename(columns=cols).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(c, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax, cbar=False, annot_kws={"size": 7})
    ax.set_title("Spearman correlations (train pairs, pairwise complete)")
    plt.tight_layout()
    return fig, {"corr_with_label": c["label (ordinal)"].drop("label (ordinal)").round(3).sort_values(ascending=False).to_dict()}


def anomalies(df: pd.DataFrame) -> dict:
    r = df.drop_duplicates("resume_id")
    both = r.dropna(subset=["r_stated_years", "r_dated_years"])
    return {
        "resumes_claiming_30plus_years": int((r["r_years"] >= 30).sum()),
        "resumes_stated_vs_dated_differ_by_5plus_years": int(((both["r_stated_years"] - both["r_dated_years"]).abs() >= 5).sum()),
        "resumes_with_both_signals": int(len(both)),
        "jds_requiring_10plus_years": int((df.drop_duplicates("jd_id")["j_req_years"] >= 10).sum()),
        "suitable_pairs_with_zero_skill_overlap": int(((df.label == "Suitable") & (df.n_overlap == 0) & (df.n_j_skills > 0)).sum()),
        "unsuitable_pairs_with_60pct_plus_coverage": int(((df.label == "Unsuitable") & (df.skill_coverage >= 0.6)).sum()),
        "suitable_pairs_short_by_3plus_years": int(((df.label == "Suitable") & (df.exp_gap <= -3)).sum()),
    }


FIGURES = {
    "02_top_skills": fig_top_skills,
    "02_coverage_vs_label": fig_coverage_vs_label,
    "02_experience": fig_experience,
    "02_education": fig_education,
    "02_job_family": fig_family,
    "02_missing_info": fig_missing,
    "02_misleading_correlations": fig_misleading,
    "02_required_years_paradox": fig_required_years_paradox,
    "02_correlation_matrix": fig_correlations,
}


def main() -> None:
    matplotlib.use("Agg")  # headless when run as a script; notebooks keep their inline backend
    df = build_pair_table("train")
    out = {"n_pairs": int(len(df)), "n_resumes": int(df.resume_id.nunique()), "n_jds": int(df.jd_id.nunique())}
    for name, fn in FIGURES.items():
        fig, stats = fn(df)
        fig.savefig(path("figures") / f"{name}.png", dpi=130)
        plt.close(fig)
        out[name] = stats
        print("saved", name)
    out["anomalies"] = anomalies(df)
    (path("metrics") / "eda_stats.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
