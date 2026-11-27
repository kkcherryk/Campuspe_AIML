"""Module 4 experiments (run after train.py):

  1. Leakage   - how much a random split / memorising the JD inflates scores.
  2. Strict    - unseen resumes AND unseen JDs (closest to CampusPe's hidden test).
  3. Ablation  - drop one feature group at a time (grouped CV) to justify the features.
  4. Embeddings- add PCA-compressed resume x JD embedding interactions as extra features.
  5. Learning curve - over/under-fitting as training data grows.

Run:  python -m talentlens.models.experiments
Outputs: reports/metrics/experiments.json, reports/figures/04_*.png, rows in experiments/log.csv
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from talentlens.config import ROOT, path
from talentlens.features.pair_features import FEATURE_GROUPS, FEATURES
from talentlens.models.common import SEED, grouped_cv, load_features, log_experiment, metrics, save_json, xy
from talentlens.models.train import model_space

sns_colors = {"grouped": "#00798c", "random": "#d1495b", "strict": "#30638e"}


def chosen_estimator() -> tuple[str, object]:
    comp = json.loads((path("metrics") / "model_comparison.json").read_text())
    name = comp["chosen"]
    est = clone(model_space()[name][0]).set_params(**comp["cv"][name]["best_params"])
    return name, est


def _with_proba(est):
    if isinstance(est, Pipeline) and isinstance(est[-1], SVC):
        return CalibratedClassifierCV(est, method="sigmoid", cv=3)
    return est


def _weights() -> np.ndarray:
    return np.array(json.loads((ROOT / "models" / "model_card.json").read_text())["class_weights"])


def fit_eval(est, train: pd.DataFrame, test: pd.DataFrame, feats=None) -> dict:
    """Same recipe as the final model: calibrated probabilities + the OOF-tuned decision weights."""
    X, y = xy(train, feats)
    Xt, yt = xy(test, feats)
    m = _with_proba(clone(est)).fit(X, y)
    p = m.predict_proba(Xt)
    return metrics(yt, (p * _weights()).argmax(1), p)


# ------------------------------------------------------------------ 0. fair comparison
def fair_comparison(df: pd.DataFrame) -> dict:
    """Every model gets the SAME recipe as the deployed one: sigmoid calibration, grouped out-of-fold
    probabilities, its own OOF-tuned class weights. (train.py's log-loss tie-break compared an already
    calibrated SVM with raw boosting probabilities - this removes that unfairness.)"""
    from sklearn.model_selection import cross_val_predict

    from talentlens.models.final import tune_class_weights

    comp = json.loads((path("metrics") / "model_comparison.json").read_text())
    dev = df[df.split.isin(["train", "val"])]
    X, y = xy(dev)
    groups = dev["jd_group"].to_numpy()
    out = {}
    for name in ["logreg", "svm", "random_forest", "hist_gb"]:
        est = clone(model_space()[name][0]).set_params(**comp["cv"][name]["best_params"])
        cal = CalibratedClassifierCV(est, method="sigmoid", cv=5)
        p = cross_val_predict(cal, X, y, groups=groups, cv=grouped_cv(), method="predict_proba", n_jobs=-1)
        w, _ = tune_class_weights(y, p)
        # per-fold macro-F1 spread, so differences can be judged against noise
        fold_f1 = []
        for _, te in grouped_cv().split(X, y, groups):
            from sklearn.metrics import f1_score
            fold_f1.append(f1_score(y[te], (p[te] * w).argmax(1), average="macro"))
        out[name] = {**metrics(y, (p * w).argmax(1), p), "fold_macro_f1_std": round(float(np.std(fold_f1)), 4),
                     "class_weights": w.tolist()}
        log_experiment("fair_calibrated_comparison", name, {"calibration": "sigmoid"}, out[name])
        print(f"  {name:14s} macro-F1 {out[name]['macro_f1']:.3f} ± {out[name]['fold_macro_f1_std']:.3f} | "
              f"log loss {out[name]['log_loss']:.3f} | ECE {out[name]['ece']:.3f}")
    return out


# ------------------------------------------------------------------ 1. leakage
def target_encode(train: pd.DataFrame, other: pd.DataFrame, col: str, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Mean label per id. Out-of-fold inside train (so the train rows don't see their own label);
    rows in `other` with an id unseen in train get the global mean. This is the 'memorise the JD' feature."""
    glob = train["y"].mean()
    tr_enc = np.full(len(train), glob)
    for a, b in StratifiedKFold(k, shuffle=True, random_state=SEED).split(train, train["y"]):
        means = train.iloc[a].groupby(col)["y"].mean()
        tr_enc[b] = train.iloc[b][col].map(means).fillna(glob).to_numpy()
    means = train.groupby(col)["y"].mean()
    return tr_enc, other[col].map(means).fillna(glob).to_numpy()


def leakage(df: pd.DataFrame, est) -> dict:
    out = {}
    g_tr, g_te = df[df.split.isin(["train", "val"])], df[df.split == "test"]
    r_tr, r_te = df[df.split_random.isin(["train", "val"])], df[df.split_random == "test"]
    out["chosen_model_grouped_split"] = fit_eval(est, g_tr, g_te)
    out["chosen_model_random_split"] = fit_eval(est, r_tr, r_te)

    # memorising model: ONLY "which JD / which resume is this" (target-encoded), no content at all
    mem = HistGradientBoostingClassifier(random_state=SEED)
    for split_name, tr, te in [("random", r_tr, r_te), ("grouped", g_tr, g_te)]:
        tj, ej = target_encode(tr, te, "jd_group")
        tr_r, te_r = target_encode(tr, te, "resume_group")
        Xtr, Xte = np.c_[tj, tr_r], np.c_[ej, te_r]
        m = clone(mem).fit(Xtr, tr["y"])
        p = m.predict_proba(Xte)
        out[f"memorise_ids_only_{split_name}_split"] = metrics(te["y"].to_numpy(), p.argmax(1), p)
    for k, v in out.items():
        log_experiment("leakage", k, {}, v)
    return out


# ------------------------------------------------------------------ 2. strict
def strict(df: pd.DataFrame, est) -> dict:
    tr, te = df[df.split_strict == "train"], df[df.split_strict == "test"]
    res = fit_eval(est, tr, te)
    res["n_train"], res["n_test"] = int(len(tr)), int(len(te))
    log_experiment("strict_unseen_resume_and_jd", "chosen", {}, res)
    return res


# ------------------------------------------------------------------ 3. ablation
def ablation(df: pd.DataFrame, est) -> dict:
    dev = df[df.split.isin(["train", "val"])]
    y, groups = dev["y"].to_numpy(), dev["jd_group"].to_numpy()
    def cv(feats):
        s = cross_val_score(clone(est), dev[feats], y, groups=groups, cv=grouped_cv(), scoring="f1_macro", n_jobs=-1)
        return {"mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
    out = {"all_features": cv(FEATURES)}
    for g, fs in FEATURE_GROUPS.items():
        out[f"without_{g}"] = cv([f for f in FEATURES if f not in fs])
        out[f"only_{g}"] = cv(fs)
    for k, v in out.items():
        log_experiment("ablation", k, {}, v)
    return out


# ------------------------------------------------------------------ 4. embeddings as features
def embedding_matrix(df: pd.DataFrame) -> np.ndarray:
    """resume_profile_vec * jd_profile_vec (element-wise, 384 dims) per pair, from cached embeddings."""
    from talentlens.features.profiles import build_jd_profile, build_resume_profile
    from talentlens.nlp.semantic import Embedder

    pairs = pd.read_parquet(path("processed") / "pairs_split.parquet").set_index("pair_id").loc[df["pair_id"]]
    emb = Embedder(path("processed") / "emb_cache.pkl")
    rv = {rid: build_resume_profile(t, emb).profile_vec for rid, t in pairs.drop_duplicates("resume_id")[["resume_id", "resume"]].itertuples(index=False)}
    jv = {jid: build_jd_profile(t, emb).profile_vec for jid, t in pairs.drop_duplicates("jd_id")[["jd_id", "jd"]].itertuples(index=False)}
    return np.stack([rv[r] * jv[j] for r, j in zip(pairs["resume_id"], pairs["jd_id"])])


def embeddings_experiment(df: pd.DataFrame, est, name: str) -> dict:
    dev = df[df.split.isin(["train", "val"])].reset_index(drop=True)
    E = embedding_matrix(dev)
    ecols = [f"emb_{i}" for i in range(E.shape[1])]
    data = pd.concat([dev[FEATURES], pd.DataFrame(E, columns=ecols)], axis=1)
    y, groups = dev["y"].to_numpy(), dev["jd_group"].to_numpy()
    out = {}
    for k in [8, 32]:
        # PCA is fitted inside each CV fold (inside the pipeline) -> no leakage from validation folds
        reduce = ColumnTransformer([("keep", "passthrough", FEATURES), ("pca", PCA(n_components=k, random_state=SEED), ecols)])
        pipe = Pipeline([("reduce", reduce), ("est", clone(est))])
        s = cross_val_score(pipe, data, y, groups=groups, cv=grouped_cv(), scoring="f1_macro", n_jobs=-1)
        out[f"features_plus_pca{k}_embeddings"] = {"mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
    only = Pipeline([("reduce", ColumnTransformer([("pca", PCA(n_components=32, random_state=SEED), ecols)])), ("est", clone(est))])
    s = cross_val_score(only, data, y, groups=groups, cv=grouped_cv(), scoring="f1_macro", n_jobs=-1)
    out["pca32_embeddings_only"] = {"mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
    for k, v in out.items():
        log_experiment("embedding_features", f"{name}+{k}", {}, v)
    return out


# ------------------------------------------------------------------ 5. learning curve
def learning(df: pd.DataFrame, est, name: str) -> dict:
    dev = df[df.split.isin(["train", "val"])]
    X, y = xy(dev)
    sizes, tr, va = learning_curve(clone(est), X, y, groups=dev["jd_group"], cv=grouped_cv(), scoring="f1_macro",
                                   train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1, shuffle=True, random_state=SEED)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arr, lab, c in [(tr, "training folds", "#d1495b"), (va, "held-out JD folds", "#00798c")]:
        ax.plot(sizes, arr.mean(1), "o-", color=c, label=lab)
        ax.fill_between(sizes, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1), color=c, alpha=0.15)
    ax.set_xlabel("training pairs")
    ax.set_ylabel("macro-F1")
    ax.set_title(f"Learning curve - {name}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path("figures") / "04_learning_curve.png", dpi=130)
    plt.close()
    return {"train_sizes": sizes.tolist(), "train_mean": tr.mean(1).round(4).tolist(), "val_mean": va.mean(1).round(4).tolist(),
            "val_std": va.std(1).round(4).tolist()}


def comparison_figure() -> None:
    comp = json.loads((path("metrics") / "model_comparison.json").read_text())
    names = list(comp["cv"])
    cvm = [comp["cv"][n]["cv_macro_f1_mean"] for n in names]
    cvs = [comp["cv"][n]["cv_macro_f1_std"] for n in names]
    tr = [comp["cv"][n]["train_macro_f1_mean"] for n in names]
    te = [comp["test"][n]["macro_f1"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - 0.27, tr, 0.27, color="#cccccc", label="train folds")
    ax.bar(x, cvm, 0.27, yerr=cvs, color="#00798c", label="grouped CV (unseen JDs)", capsize=3)
    ax.bar(x + 0.27, te, 0.27, color="#30638e", label="held-out test (unseen JDs)")
    ax.set_xticks(x, [n.replace("baseline_", "base: ") for n in names], rotation=15)
    ax.set_ylabel("macro-F1")
    ax.set_title("Model comparison (chosen: " + comp["chosen"] + ")")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path("figures") / "04_model_comparison.png", dpi=130)
    plt.close()


def leakage_figure(lk: dict, st: dict) -> None:
    items = [("Chosen model\nrandom split", lk["chosen_model_random_split"]["macro_f1"], "random"),
             ("Chosen model\nJD-grouped split", lk["chosen_model_grouped_split"]["macro_f1"], "grouped"),
             ("Chosen model\nstrict (unseen\nresume + JD)", st["macro_f1"], "strict"),
             ("IDs only (no content)\nrandom split", lk["memorise_ids_only_random_split"]["macro_f1"], "random"),
             ("IDs only (no content)\nJD-grouped split", lk["memorise_ids_only_grouped_split"]["macro_f1"], "grouped")]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.bar([i[0] for i in items], [i[1] for i in items], color=[sns_colors[i[2]] for i in items])
    for i, it in enumerate(items):
        ax.text(i, it[1] + 0.01, f"{it[1]:.3f}", ha="center")
    ax.set_ylabel("macro-F1 on test")
    ax.set_title("How splitting changes the score: memorising IDs looks good only when IDs leak")
    plt.tight_layout()
    plt.savefig(path("figures") / "04_leakage.png", dpi=130)
    plt.close()


def main() -> None:
    t0 = time.time()
    df = load_features()
    name, est = chosen_estimator()
    print("chosen:", name)
    out = {"chosen": name}
    print("fair calibrated comparison (OOF, grouped):")
    out["fair_comparison"] = fair_comparison(df)
    save_json(out, path("metrics") / "experiments.json")
    out["leakage"] = leakage(df, est); print("leakage done", json.dumps({k: v["macro_f1"] for k, v in out["leakage"].items()}))
    out["strict"] = strict(df, est); print("strict:", out["strict"]["macro_f1"])
    out["ablation"] = ablation(df, est); print("ablation done")
    out["learning_curve"] = learning(df, est, name); print("learning curve done")
    out["embeddings"] = embeddings_experiment(df, est, name); print("embeddings:", out["embeddings"])
    comparison_figure()
    leakage_figure(out["leakage"], out["strict"])
    save_json(out, path("metrics") / "experiments.json")
    print(json.dumps({"ablation": out["ablation"]}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
