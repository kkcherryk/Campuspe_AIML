"""Module 7 - global explainability on the TEST split (unseen JDs).

Run:  python -m talentlens.models.explain_report

1. Mean |exact group Shapley| over 300 test pairs (how much each group moves the score).
2. Grouped permutation importance: shuffle a whole group across test pairs, measure the drop in macro-F1
   and the rise in log loss (5 repeats). Independent of Shapley - if both agree, the story is robust.
3. Faithfulness check: for each pair, resetting the group with the largest |Shapley| to its typical value
   should move the score more than resetting a random other group.
Outputs: reports/metrics/explainability.json, reports/figures/07_*.png
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

from talentlens.config import ROOT, path
from talentlens.inference.explain import GROUP_LABELS, GROUPS, _score, baseline_row, group_shapley
from talentlens.models.common import SEED, save_json
from talentlens.models.train_emb import load_with_embeddings


def main() -> None:
    model = joblib.load(ROOT / "models" / "final_model.joblib")
    df = load_with_embeddings()
    test = df[df.split == "test"].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    sample = test.sample(300, random_state=SEED).reset_index(drop=True)
    groups = [g for g in GROUPS if all(c in model.features for c in GROUPS[g])]

    # 1. Shapley
    shap_rows, checks = [], []
    for i in range(len(sample)):
        gs = group_shapley(model, sample.iloc[[i]][model.features])
        shap_rows.append(gs["contributions"]); checks.append(abs(gs["check_sum"]))
    S = pd.DataFrame(shap_rows)
    mean_abs = S.abs().mean().sort_values(ascending=False)
    by_label = S.assign(label=sample["label"].to_numpy()).groupby("label").mean().round(2)

    # 2. permutation importance (grouped)
    X, y = test[model.features], test["y"].to_numpy()
    p0 = model.predict_proba(X)
    f0, l0 = f1_score(y, model.decide(p0), average="macro"), log_loss(y, p0)
    perm = {}
    for g in groups:
        drops, rises = [], []
        for _ in range(5):
            Xp = X.copy()
            idx = rng.permutation(len(Xp))
            Xp[GROUPS[g]] = Xp[GROUPS[g]].to_numpy()[idx]
            p = model.predict_proba(Xp)
            drops.append(f0 - f1_score(y, model.decide(p), average="macro")); rises.append(log_loss(y, p) - l0)
        perm[g] = {"macro_f1_drop": round(float(np.mean(drops)), 4), "macro_f1_drop_std": round(float(np.std(drops)), 4),
                   "log_loss_rise": round(float(np.mean(rises)), 4)}

    # 3. faithfulness: reset top group vs random other group
    base = baseline_row()
    wins, deltas_top, deltas_rand = 0, [], []
    for i in range(len(sample)):
        row = sample.iloc[[i]][model.features]
        full = _score(model, row)[0]
        contrib = S.iloc[i]
        top = contrib.abs().idxmax()
        other = rng.choice([g for g in groups if g != top])
        def reset(g):
            r = row.copy(); r[GROUPS[g]] = base[GROUPS[g]].to_numpy(); return _score(model, r)[0]
        dt, dr = abs(full - reset(top)), abs(full - reset(other))
        deltas_top.append(dt); deltas_rand.append(dr); wins += dt > dr
    faith = {"share_top_group_moves_score_more_than_random_group": round(wins / len(sample), 3),
             "mean_abs_change_top_group": round(float(np.mean(deltas_top)), 2),
             "mean_abs_change_random_group": round(float(np.mean(deltas_rand)), 2),
             "max_additivity_error": float(max(checks))}

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ax[0].barh([GROUP_LABELS[g] for g in mean_abs.index[::-1]], mean_abs.values[::-1], color="#00798c")
    ax[0].set_xlabel("mean |contribution| to score (points)"); ax[0].set_title("Exact group Shapley, 300 test pairs")
    pi = pd.Series({g: v["macro_f1_drop"] for g, v in perm.items()}).sort_values()
    ax[1].barh([GROUP_LABELS[g] for g in pi.index], pi.values, color="#30638e",
               xerr=[perm[g]["macro_f1_drop_std"] for g in pi.index])
    ax[1].set_xlabel("macro-F1 drop when group is shuffled"); ax[1].set_title("Grouped permutation importance (test)")
    plt.tight_layout(); plt.savefig(path("figures") / "07_global_importance.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(8, 4))
    by_label.T.rename(index=GROUP_LABELS)[["Unsuitable", "Partially Suitable", "Suitable"]].plot.barh(
        ax=ax, color=["#d1495b", "#edae49", "#00798c"])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("mean contribution to score (points)"); ax.set_title("What pushes scores up or down, by true label (test)")
    plt.tight_layout(); plt.savefig(path("figures") / "07_contributions_by_label.png", dpi=130); plt.close()

    out = {"mean_abs_group_shapley": mean_abs.round(2).to_dict(), "mean_group_shapley_by_true_label": by_label.to_dict("index"),
           "grouped_permutation_importance": perm, "baseline_test_macro_f1": round(float(f0), 4),
           "faithfulness": faith, "n_pairs_shapley": len(sample)}
    save_json(out, path("metrics") / "explainability.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
