"""Step 5 — audit the ground-truth labels and class balance (we do NOT relabel anything).

Run:  python -m talentlens.data.label_audit
Input : data/processed/pairs_split.parquet
Output: reports/figures/01_label_distribution.png
        reports/figures/01_label_vs_tfidf_similarity.png
        reports/metrics/label_audit.json
        reports/label_audit_sample.csv   (stratified sample for manual reading)

Questions answered:
  1. How imbalanced are the classes overall and per split?
  2. Do labels agree with an *independent weak signal*? We use plain TF-IDF cosine similarity
     between resume and JD. If labels were random, similarity would not differ by class.
     If similarity alone separated classes perfectly, the task would be trivial and suspicious.
  3. How noisy are labels? We estimate this from: (a) the overlap of similarity distributions
     between classes; (b) a manual read of a stratified sample (findings written in docs).
  4. Is the label tied to the JD alone? If most JDs only ever get ONE label, a model could
     learn "this JD -> No Fit" without reading the resume -> leakage risk (shows why we group-split).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

from talentlens.config import ROOT, load_config, path

ORDER = load_config()["labels"]["order"]
PALETTE = {"Unsuitable": "#d1495b", "Partially Suitable": "#edae49", "Suitable": "#00798c"}


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(path("processed") / "pairs_split.parquet")
    fig_dir, out = path("figures"), {}

    # 1. class balance
    counts = df["label"].value_counts().reindex(ORDER)
    out["label_counts"] = counts.to_dict()
    out["label_share"] = (counts / counts.sum()).round(4).to_dict()
    out["imbalance_ratio_max_min"] = round(float(counts.max() / counts.min()), 2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=PALETTE, ax=ax[0], legend=False)
    ax[0].set_title("Label distribution (all clean pairs)")
    ax[0].set_ylabel("pairs")
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v}\n({v / counts.sum():.0%})", ha="center", va="bottom", fontsize=9)
    share = df.groupby("split")["label"].value_counts(normalize=True).unstack()[ORDER].loc[["train", "val", "test"]]
    share.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax[1], rot=0)
    ax[1].set_title("Class share per split (stratified group split)")
    ax[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "01_label_distribution.png", dpi=130)
    plt.close()

    # 2. weak-signal agreement (fit TF-IDF on TRAIN only -> no test information used)
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_features=50_000)
    tr = df[df.split == "train"]
    vec.fit(pd.concat([tr["resume"], tr["jd"]]))
    R, J = vec.transform(df["resume"]), vec.transform(df["jd"])
    df["tfidf_sim"] = np.asarray(R.multiply(J).sum(axis=1)).ravel()

    rho, p = spearmanr(df["y"], df["tfidf_sim"])
    H, pk = kruskal(*[df.loc[df.label == c, "tfidf_sim"] for c in ORDER])
    out["tfidf_sim_by_label"] = df.groupby("label")["tfidf_sim"].describe()[["mean", "50%", "std"]].round(4).reindex(ORDER).to_dict("index")
    out["spearman_label_vs_tfidf"] = {"rho": round(float(rho), 4), "p_value": float(p)}
    out["kruskal_wallis"] = {"H": round(float(H), 2), "p_value": float(pk)}

    # overlap: share of 'Suitable' pairs with similarity below the 'Unsuitable' median
    med_unsuit = df.loc[df.label == "Unsuitable", "tfidf_sim"].median()
    out["share_suitable_below_unsuitable_median"] = round(float((df.loc[df.label == "Suitable", "tfidf_sim"] < med_unsuit).mean()), 4)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="label", y="tfidf_sim", order=ORDER, hue="label", palette=PALETTE, ax=ax, legend=False, showfliers=False)
    ax.set_title(f"TF-IDF resume-JD similarity by label (Spearman rho={rho:.2f})")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(fig_dir / "01_label_vs_tfidf_similarity.png", dpi=130)
    plt.close()

    # 4. label purity per JD
    per_jd = df.groupby("jd_group").agg(n=("y", "size"), n_labels=("y", "nunique"), maj=("y", lambda s: s.value_counts(normalize=True).iloc[0]))
    multi = per_jd[per_jd.n >= 2]
    out["jd_groups_total"] = int(len(per_jd))
    out["jd_groups_with_2plus_rows"] = int(len(multi))
    out["share_multi_row_jds_with_single_label"] = round(float((multi.n_labels == 1).mean()), 4) if len(multi) else None
    out["rows_per_jd_group"] = per_jd["n"].describe().round(2).to_dict()
    # accuracy of a "JD-only" predictor (majority label of the JD) — upper bound of what pure memorisation of the JD could give
    out["jd_majority_label_agreement"] = round(float((per_jd.maj * per_jd.n).sum() / per_jd.n.sum()), 4)

    # 3. manual-review sample
    sample = df.groupby("label").sample(n=10, random_state=cfg["seed"])
    sample.assign(resume=sample.resume.str[:600], jd=sample.jd.str[:600])[["label", "tfidf_sim", "resume", "jd"]].to_csv(ROOT / "reports" / "label_audit_sample.csv", index=False)

    (path("metrics") / "label_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
