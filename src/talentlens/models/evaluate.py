"""Module 6 - evaluate the final model and collect hard cases for error analysis.

Run:  python -m talentlens.models.evaluate        (after the final model + conformal.json exist)

Evaluations (all on data the model never trained on):
  * test   - JD-grouped held-out split (unseen job descriptions)
  * strict - model refit on strict-train, evaluated on unseen resumes AND unseen JDs
  * external - different source (GPT-4o JDs, Pakistani resumes): can the score separate
               "JD written for this resume" from "random JD"? (ROC-AUC) + rank agreement with GPT-4o score
Slices: JD family, resume family, same/different family, missing experience/education info,
        confidence level (conformal set size).
Outputs: reports/metrics/evaluation.json, reports/figures/06_*.png, reports/error_cases.json
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from talentlens.config import ROOT, path
from talentlens.features.pair_features import EMB_FEATURES, FEATURES
from talentlens.models.common import CLASSES, metrics, save_json, score_from_proba
from talentlens.models.train_emb import load_with_embeddings

SHORT = ["Unsuit.", "Partial", "Suitable"]


def _model():
    return joblib.load(ROOT / "models" / "final_model.joblib")


def _predict(model, df):
    p = model.predict_proba(df)
    return p, model.decide(p)


def confusion_fig(y, pred, title, ax):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    cmn = cm / cm.sum(1, keepdims=True)
    sns.heatmap(cmn, annot=np.array([[f"{cmn[i, j]:.0%}\n({cm[i, j]})" for j in range(3)] for i in range(3)]),
                fmt="", cmap="Blues", cbar=False, xticklabels=SHORT, yticklabels=SHORT, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    return cm.tolist()


def slice_table(df, y, pred, proba, by) -> list[dict]:
    rows = []
    for key, idx in df.groupby(by).indices.items():
        if len(idx) < 30:
            continue
        yy, pp = y[idx], pred[idx]
        rows.append({"slice": str(key), "n": int(len(idx)), "n_jds": int(df.iloc[idx]["jd_group"].nunique()),
                     "macro_f1": round(float(f1_score(yy, pp, average="macro", labels=[0, 1, 2])), 3),
                     "accuracy": round(float((yy == pp).mean()), 3),
                     "share_suitable_true": round(float((yy == 2).mean()), 3),
                     "share_suitable_pred": round(float((pp == 2).mean()), 3)})
    return sorted(rows, key=lambda r: -r["n"])


def reliability_fig(y, proba, ax):
    conf = proba.max(1)
    correct = proba.argmax(1) == y
    bins = np.linspace(0.3, 1.0, 8)
    mids, accs, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.sum() >= 15:
            mids.append(conf[m].mean()); accs.append(correct[m].mean()); ns.append(int(m.sum()))
    ax.plot([0.3, 1], [0.3, 1], "--", color="grey", lw=1, label="perfect calibration")
    ax.plot(mids, accs, "o-", color="#00798c", label="final model (test)")
    for x, a, n in zip(mids, accs, ns):
        ax.text(x, a + 0.02, str(n), fontsize=7, ha="center")
    ax.set_xlabel("predicted probability of top class")
    ax.set_ylabel("observed accuracy")
    ax.set_title("Reliability diagram (test)")
    ax.legend(fontsize=8)


def main() -> None:
    df = load_with_embeddings()
    model = _model()
    conf = json.loads((ROOT / "models" / "conformal.json").read_text())
    out = {}

    # ---------------- test (unseen JDs)
    test = df[df.split == "test"].reset_index(drop=True)
    yt = test["y"].to_numpy()
    pt, predt = _predict(model, test)
    out["test"] = metrics(yt, predt, pt)
    sets = (1 - pt) <= conf["q_hat"]
    test["set_size"] = sets.sum(1)
    test["missing_exp_info"] = np.where(test["cand_years_missing"] == 1, "resume: no years", np.where(test["req_years_missing"] == 1, "JD: no years", "both stated"))
    test["family_relation"] = np.where(test["family_match"] == 1, "same family", "different family")

    # ---------------- strict (refit the same recipe on strict-train)
    s_tr, s_te = df[df.split_strict == "train"], df[df.split_strict == "test"].reset_index(drop=True)
    cal = CalibratedClassifierCV(clone(model.estimator.estimator), method="sigmoid", cv=5)
    cal.fit(s_tr[model.features], s_tr["y"])
    ps = cal.predict_proba(s_te[model.features])
    preds = (ps * model.class_weights).argmax(1)
    ys = s_te["y"].to_numpy()
    out["strict"] = metrics(ys, preds, ps)

    # ---------------- external (different source)
    ext = pd.read_parquet(path("processed") / "features_external.parquet")
    eemb = pd.read_parquet(path("processed") / "pair_emb_external.parquet")
    ext = pd.concat([ext, eemb[EMB_FEATURES]], axis=1)
    pe = model.predict_proba(ext)
    se = score_from_proba(pe)
    is_match = (ext["relation"] == "match").to_numpy().astype(int)
    out["external"] = {"n": int(len(ext)), "n_match": int(is_match.sum()),
                       "roc_auc_score_match_vs_random_jd": round(float(roc_auc_score(is_match, se)), 4),
                       "spearman_score_vs_gpt4o": round(float(spearmanr(se, ext["gpt_score"])[0]), 4),
                       "mean_score_match": round(float(se[is_match == 1].mean()), 1),
                       "mean_score_mismatch": round(float(se[is_match == 0].mean()), 1),
                       "share_predicted_unsuitable_match": round(float((model.decide(pe)[is_match == 1] == 0).mean()), 3),
                       "share_predicted_unsuitable_mismatch": round(float((model.decide(pe)[is_match == 0] == 0).mean()), 3)}
    # keyword baseline on the same external task, for reference
    out["external"]["roc_auc_tfidf_only"] = round(float(roc_auc_score(is_match, ext["tfidf_sim"])), 4)

    # ---------------- slices (test)
    out["slices"] = {
        "jd_family": slice_table(test, yt, predt, pt, "j_family"),
        "resume_family": slice_table(test, yt, predt, pt, "r_family"),
        "family_relation": slice_table(test, yt, predt, pt, "family_relation"),
        "experience_info": slice_table(test, yt, predt, pt, "missing_exp_info"),
        "conformal_set_size": slice_table(test, yt, predt, pt, "set_size"),
    }

    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    out["confusion_test"] = confusion_fig(yt, predt, f"Test: unseen JDs (macro-F1 {out['test']['macro_f1']:.3f})", ax[0])
    out["confusion_strict"] = confusion_fig(ys, preds, f"Strict: unseen resume + JD ({out['strict']['macro_f1']:.3f})", ax[1])
    plt.tight_layout(); plt.savefig(path("figures") / "06_confusion_matrices.png", dpi=130); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    reliability_fig(yt, pt, ax[0])
    ax[1].hist(se[is_match == 1], bins=25, alpha=0.7, color="#00798c", label="JD written for this resume")
    ax[1].hist(se[is_match == 0], bins=25, alpha=0.7, color="#d1495b", label="random JD")
    ax[1].set_xlabel("matching score"); ax[1].set_title(f"External data: ROC-AUC {out['external']['roc_auc_score_match_vs_random_jd']:.2f}")
    ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path("figures") / "06_calibration_and_external.png", dpi=130); plt.close()

    fam = pd.DataFrame(out["slices"]["jd_family"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(fam["slice"] + "  (" + fam["n_jds"].astype(str) + " JDs)", fam["macro_f1"], color="#30638e")
    ax.axvline(out["test"]["macro_f1"], color="black", ls="--", lw=1, label="overall")
    ax.set_xlabel("macro-F1 (test)"); ax.set_title("Performance by job family (test, unseen JDs)"); ax.legend()
    plt.tight_layout(); plt.savefig(path("figures") / "06_by_job_family.png", dpi=130); plt.close()

    # ---------------- hard cases for error analysis
    pairs = pd.read_parquet(path("processed") / "pairs_split.parquet").set_index("pair_id")
    test["p_unsuit"], test["p_partial"], test["p_suit"] = pt[:, 0], pt[:, 1], pt[:, 2]
    test["pred"] = predt
    test["score"] = score_from_proba(pt)
    picks = {
        "confident_false_suitable": test[(test.y == 0) & (test.pred == 2)].nlargest(3, "p_suit"),
        "confident_false_unsuitable": test[(test.y == 2) & (test.pred == 0)].nlargest(3, "p_unsuit"),
        "partial_confused_with_suitable": test[(test.y == 1) & (test.pred == 2)].nlargest(2, "p_suit"),
        "high_coverage_but_unsuitable": test[(test.y == 0) & (test.mand_cov >= 0.8)].nlargest(2, "mand_cov"),
        "zero_coverage_but_suitable": test[(test.y == 2) & (test.mand_cov.fillna(0) == 0)].head(2),
    }
    cases = []
    for kind, sub in picks.items():
        for _, row in sub.iterrows():
            src = pairs.loc[row.pair_id]
            cases.append({"kind": kind, "pair_id": row.pair_id, "true": CLASSES[int(row.y)], "pred": CLASSES[int(row.pred)],
                          "score": round(float(row.score), 1),
                          "probs": [round(float(row.p_unsuit), 3), round(float(row.p_partial), 3), round(float(row.p_suit), 3)],
                          "jd_family": row.j_family, "resume_family": row.r_family,
                          "features": {k: (None if pd.isna(row[k]) else round(float(row[k]), 3)) for k in FEATURES},
                          "resume_head": src.resume[:700], "jd_head": src.jd[:700]})
    save_json(cases, ROOT / "reports" / "error_cases.json")
    save_json(out, path("metrics") / "evaluation.json")
    print(json.dumps({k: out[k] for k in ("test", "strict", "external")}, indent=1)[:3000])
    print(json.dumps(out["slices"], indent=1)[:3500])


if __name__ == "__main__":
    main()
