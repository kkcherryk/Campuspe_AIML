"""Module 4 - train, tune and compare models; calibrate and save the final one.

Run:  python -m talentlens.models.train
Data:  "dev" = train + val split (JD-grouped) -> 5-fold StratifiedGroupKFold by jd_group for tuning.
       "test" = held-out JD-grouped test split, used ONCE at the end for the chosen model.
Metric for selection: macro-F1 (treats the three classes equally; accuracy would reward
       predicting "Unsuitable" for everything at 50%).
Outputs: models/final_model.joblib, models/model_card.json, reports/metrics/model_comparison.json,
         experiments/log.csv (one row per tuned model / experiment)
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from talentlens import __version__
from talentlens.config import ROOT, path
from talentlens.features.pair_features import FEATURE_GROUPS, FEATURES
from talentlens.models.common import (CLASSES, SEED, ClipToTrainRange, grouped_cv, load_features, log_experiment,
                                      metrics, save_json, xy)
from talentlens.models.final import TalentLensModel, tune_class_weights

SIMPLICITY = ["logreg", "svm", "random_forest", "hist_gb"]  # used to break near-ties: prefer simpler


def _dense(est):
    """Clip to training range + impute (median) + scale - linear models and SVMs need complete, comparable inputs."""
    return Pipeline([("clip", ClipToTrainRange()), ("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("model", est)])


def model_space() -> dict[str, tuple]:
    keyword_only = ColumnTransformer([("kw", Pipeline([("impute", SimpleImputer(strategy="median")),
                                                       ("scale", StandardScaler())]), ["tfidf_sim"])])
    return {
        "baseline_majority": (DummyClassifier(strategy="most_frequent"), {}),
        "baseline_stratified": (DummyClassifier(strategy="stratified", random_state=SEED), {}),
        "baseline_keyword_lr": (Pipeline([("cols", keyword_only),
                                          ("model", LogisticRegression(class_weight="balanced", max_iter=2000))]), {}),
        "logreg": (_dense(LogisticRegression(class_weight="balanced", max_iter=5000)),
                   {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
        "svm": (_dense(SVC(kernel="rbf", class_weight="balanced", random_state=SEED)),
                {"model__C": [0.3, 1, 3, 10], "model__gamma": ["scale", 0.01, 0.03]}),
        "random_forest": (Pipeline([("clip", ClipToTrainRange()), ("impute", SimpleImputer(strategy="median")),
                                    ("model", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                                     n_jobs=-1, random_state=SEED))]),
                          {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [5, 20, 50, 100],
                           "model__max_features": ["sqrt", 0.5]}),
        "hist_gb": (Pipeline([("clip", ClipToTrainRange()),
                              ("model", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED,
                                                                       early_stopping=False))]),
                    # includes strongly regularised settings (shallow trees, big leaves): run 1 hit train F1 = 1.0
                    {"model__learning_rate": [0.03, 0.1], "model__max_depth": [3, None], "model__max_leaf_nodes": [15, 31],
                     "model__min_samples_leaf": [20, 100], "model__l2_regularization": [0.0, 1.0],
                     "model__max_iter": [150, 300]}),
    }


def probas_oof(est, X, y, groups) -> np.ndarray:
    """Out-of-fold probabilities on dev (each row predicted by a model that never saw its JD)."""
    if not hasattr(est, "predict_proba") or isinstance(est, Pipeline) and isinstance(est[-1], SVC):
        est = CalibratedClassifierCV(est, method="sigmoid", cv=3)
    return cross_val_predict(est, X, y, groups=groups, cv=grouped_cv(), method="predict_proba", n_jobs=-1)


def main() -> None:
    t0 = time.time()
    df = load_features()
    dev = df[df.split.isin(["train", "val"])].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    X, y = xy(dev)
    groups = dev["jd_group"].to_numpy()
    Xt, yt = xy(test)
    print(f"dev {len(dev)} pairs ({dev.jd_group.nunique()} JD groups) | test {len(test)} pairs")

    results, tuned = {}, {}
    for name, (est, grid) in model_space().items():
        t = time.time()
        gs = GridSearchCV(est, grid or {}, scoring="f1_macro", cv=grouped_cv(), n_jobs=-1, return_train_score=True,
                          error_score="raise")
        gs.fit(X, y, groups=groups)
        i = gs.best_index_
        cv = gs.cv_results_
        res = {"cv_macro_f1_mean": round(float(cv["mean_test_score"][i]), 4),
               "cv_macro_f1_std": round(float(cv["std_test_score"][i]), 4),
               "train_macro_f1_mean": round(float(cv["mean_train_score"][i]), 4),
               "overfit_gap": round(float(cv["mean_train_score"][i] - cv["mean_test_score"][i]), 4),
               "best_params": gs.best_params_, "n_candidates": len(cv["params"]),
               "fit_seconds": round(time.time() - t, 1)}
        proba = probas_oof(gs.best_estimator_, X, y, groups)
        res["oof"] = metrics(y, proba.argmax(1), proba)
        # decision rule tuned on this model's own out-of-fold probabilities (fair comparison)
        w, _ = tune_class_weights(y, proba)
        res["class_weights"] = w.tolist()
        res["oof_weighted"] = metrics(y, (proba * w).argmax(1), proba)
        results[name], tuned[name] = res, gs.best_estimator_
        log_experiment("grouped_cv_tuning", name, gs.best_params_, {k: v for k, v in res.items() if k != "best_params"})
        print(f"{name:22s} CV macro-F1 {res['cv_macro_f1_mean']:.3f} ± {res['cv_macro_f1_std']:.3f} | "
              f"train {res['train_macro_f1_mean']:.3f} | gap {res['overfit_gap']:+.3f} | "
              f"OOF prob-argmax {res['oof']['macro_f1']:.3f} -> weighted {res['oof_weighted']['macro_f1']:.3f} | {res['fit_seconds']}s")

    # ---- selection on what will actually be deployed: probabilities + tuned decision rule ----
    # best OOF weighted macro-F1; if a simpler model is within one CV std, prefer it
    key = lambda k: results[k]["oof_weighted"]["macro_f1"]
    cands = {k: v for k, v in results.items() if k in SIMPLICITY}
    best = max(cands, key=key)
    tol = cands[best]["cv_macro_f1_std"]
    for k in SIMPLICITY:
        if key(k) >= key(best) - tol and SIMPLICITY.index(k) < SIMPLICITY.index(best):
            print(f"near-tie: {k} is within 1 std of {best} and simpler -> considered")
            best_simple = k
            break
    else:
        best_simple = best
    chosen = best if results[best]["oof"]["log_loss"] <= results[best_simple]["oof"]["log_loss"] else best_simple
    print(f"best CV: {best}; chosen after simplicity/log-loss check: {chosen}")

    # ---- calibration: compare none / sigmoid / isotonic on out-of-fold log loss ----
    base = tuned[chosen]
    cal_results, cal_probs = {}, {}
    for method in ["none", "sigmoid", "isotonic"]:
        if method == "none":
            if not hasattr(base, "predict_proba") or (isinstance(base, Pipeline) and isinstance(base[-1], SVC)):
                continue
            est = base
        else:
            est = CalibratedClassifierCV(base, method=method, cv=5)
        p = cross_val_predict(est, X, y, groups=groups, cv=grouped_cv(), method="predict_proba", n_jobs=-1)
        cal_results[method], cal_probs[method] = metrics(y, p.argmax(1), p), p
    cal_method = min(cal_results, key=lambda m: cal_results[m]["log_loss"])
    print("calibration (OOF):", {m: (r["log_loss"], r["ece"], r["macro_f1"]) for m, r in cal_results.items()}, "->", cal_method)
    log_experiment("calibration", chosen, {"compared": list(cal_results)}, cal_results, f"chosen={cal_method}")

    # decision rule for the final calibrated model, tuned on its OUT-OF-FOLD probabilities only
    weights, oof_f1 = tune_class_weights(y, cal_probs[cal_method])
    print(f"class weights (OOF-tuned): {weights.tolist()} -> OOF macro-F1 {oof_f1:.3f}")
    log_experiment("decision_rule", chosen, {"class_weights": weights.tolist()}, {"oof_macro_f1": round(oof_f1, 4)})

    est = base if cal_method == "none" else CalibratedClassifierCV(base, method=cal_method, cv=5)
    est.fit(X, y)
    final = TalentLensModel(est, weights, FEATURES)
    pt = final.predict_proba(Xt)
    test_metrics = metrics(yt, final.decide(pt), pt)
    test_metrics_argmax = metrics(yt, pt.argmax(1), pt)
    print("TEST (unseen JDs):", test_metrics)
    log_experiment("final_test", chosen, {"calibration": cal_method, "class_weights": weights.tolist()}, test_metrics,
                   "held-out JD-grouped test split")

    # every model on test, with plain argmax and with its own OOF-tuned weights
    base_test = {}
    for name in ["baseline_majority", "baseline_stratified", "baseline_keyword_lr"] + SIMPLICITY:
        m = tuned[name]
        if isinstance(m, Pipeline) and isinstance(m[-1], SVC):
            m = CalibratedClassifierCV(m, method="sigmoid", cv=5)
        m.fit(X, y)
        p = m.predict_proba(Xt)
        w = np.array(results[name]["class_weights"])
        base_test[name] = {**metrics(yt, (p * w).argmax(1), p), "macro_f1_plain_argmax": metrics(yt, p.argmax(1), p)["macro_f1"]}

    joblib.dump(final, ROOT / "models" / "final_model.joblib")
    card = {
        "model": chosen, "calibration": cal_method, "talentlens_version": __version__, "features": FEATURES,
        "feature_groups": FEATURE_GROUPS, "classes": CLASSES, "seed": SEED,
        "score_definition": "100 * (P(Suitable) + 0.5 * P(Partially Suitable))",
        "label_rule": "argmax(P(class) * class_weights); weights tuned on out-of-fold predictions for macro-F1",
        "class_weights": weights.tolist(),
        "test_metrics_plain_argmax": test_metrics_argmax,
        "training_data": {"dev_pairs": int(len(dev)), "dev_jd_groups": int(dev.jd_group.nunique()),
                          "source": "cnamuangtoun/resume-job-description-fit (cleaned, JD-grouped split)"},
        "cv": {"scheme": "StratifiedGroupKFold(5) grouped by jd_group", "chosen_cv": results[chosen]},
        "test_metrics_unseen_jds": test_metrics,
        "intended_use": "screening support; ranks and explains fit. Not for automated rejection.",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(card, ROOT / "models" / "model_card.json")
    save_json({"cv": results, "test": base_test, "calibration": cal_results, "chosen": chosen,
               "final_test": test_metrics, "final_test_plain_argmax": test_metrics_argmax},
              path("metrics") / "model_comparison.json")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
