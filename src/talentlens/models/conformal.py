"""Uncertainty for the final model: split-conformal prediction sets + empirical score bands.

Run:  python -m talentlens.models.conformal     (after train_emb.py)

Both come from OUT-OF-FOLD probabilities of the final recipe on dev (each pair predicted by a model
that never saw its JD), so they describe behaviour on unseen job descriptions.

1. Conformal prediction set (target coverage 80%; 90% was compared and documented):
     nonconformity s = 1 - P(true class);  q = the ceil((n+1)*coverage)/n quantile of s.
     For a new pair, the set = every class with 1 - P(class) <= q.
   Guarantee: if new pairs look like the calibration pairs (exchangeable), the set contains the
   true label at least 80% of the time. A one-class set = confident; two or three classes = the
   model genuinely cannot tell. This is the "uncertainty where statistically justified" output.
   Caveat: the guarantee holds on average, not per case, and weakens if CampusPe's data differs.

2. Score bands: what each range of the 0-100 score actually meant on unseen JDs.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict

from talentlens.config import ROOT, path
from talentlens.features.pair_features import EMB_FEATURES, FEATURES
from talentlens.models.common import CLASSES, grouped_cv, save_json, score_from_proba
from talentlens.models.train_emb import load_with_embeddings

COVERAGE = 0.80  # 0.9 gave no single-class sets at all (always 2-3 classes); 0.8 keeps 79% test coverage with 27% confident single answers
BANDS = [(0, 35), (35, 50), (50, 65), (65, 101)]


def main() -> None:
    import joblib
    from sklearn.base import clone

    # rebuild exactly the deployed recipe (whatever model + feature set was finally saved)
    final = joblib.load(ROOT / "models" / "final_model.joblib")
    est = clone(final.estimator.estimator)
    df = load_with_embeddings()
    dev = df[df.split.isin(["train", "val"])].reset_index(drop=True)
    y, groups = dev["y"].to_numpy(), dev["jd_group"].to_numpy()
    p = cross_val_predict(CalibratedClassifierCV(est, method="sigmoid", cv=5), dev[final.features], y,
                          groups=groups, cv=grouped_cv(), method="predict_proba", n_jobs=-1)

    n = len(y)
    s = 1 - p[np.arange(n), y]
    level = min(1.0, np.ceil((n + 1) * COVERAGE) / n)
    q = float(np.quantile(s, level, method="higher"))
    sets = (1 - p) <= q
    sizes = sets.sum(1)
    covered = sets[np.arange(n), y]

    # empirical check on the held-out test split with the saved final model
    import joblib
    model = joblib.load(ROOT / "models" / "final_model.joblib")
    test = df[df.split == "test"]
    pt = model.predict_proba(test)
    st = (1 - pt) <= q
    yt = test["y"].to_numpy()

    score = score_from_proba(p)
    bands = []
    for lo, hi in BANDS:
        m = (score >= lo) & (score < hi)
        if m.any():
            share = {c: round(float((y[m] == i).mean()), 3) for i, c in enumerate(CLASSES)}
            bands.append({"range": f"{lo}-{min(hi, 100)}", "share_of_pairs": round(float(m.mean()), 3), "label_mix": share})

    out = {
        "target_coverage": COVERAGE, "q_hat": round(q, 4), "n_calibration": int(n),
        "oof_coverage": round(float(covered.mean()), 4),
        "oof_set_size_distribution": {str(k): round(float((sizes == k).mean()), 3) for k in (1, 2, 3)},
        "oof_coverage_by_set_size": {str(k): round(float(covered[sizes == k].mean()), 3) for k in (1, 2, 3) if (sizes == k).any()},
        "test_coverage": round(float(st[np.arange(len(yt)), yt].mean()), 4),
        "test_set_size_distribution": {str(k): round(float((st.sum(1) == k).mean()), 3) for k in (1, 2, 3)},
        "score_bands": bands,
    }
    save_json(out, ROOT / "models" / "conformal.json")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
