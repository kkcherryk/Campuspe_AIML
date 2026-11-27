"""Quick feature report on the TRAIN split: per-feature signal and missing rates.

Run:  python -m talentlens.features.report
Output: reports/figures/03_feature_signal.png, reports/metrics/feature_signal.json
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

from talentlens.config import path
from talentlens.features.pair_features import FEATURE_GROUPS, FEATURES

COLORS = {"skills": "#30638e", "experience": "#edae49", "education": "#8f6593", "semantic": "#00798c", "context": "#888888"}


def main() -> None:
    df = pd.read_parquet(path("processed") / "features.parquet")
    tr = df[df.split == "train"]
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    rows = []
    for f in FEATURES:
        d = tr[[f, "y"]].dropna()
        rho = spearmanr(d[f], d["y"])[0] if d[f].nunique() > 1 else float("nan")
        rows.append({"feature": f, "group": group_of[f], "spearman_vs_label": round(float(rho), 3),
                     "missing_rate": round(float(tr[f].isna().mean()), 3), "n": int(len(d))})
    rep = pd.DataFrame(rows).sort_values("spearman_vs_label", key=abs, ascending=True)

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(rep.feature, rep.spearman_vs_label, color=[COLORS[g] for g in rep.group])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title("Each feature's Spearman correlation with the label (train split)")
    ax.set_xlabel("rho  (0 = Unsuitable ... 2 = Suitable)")
    for g, c in COLORS.items():
        ax.barh([], [], color=c, label=g)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(path("figures") / "03_feature_signal.png", dpi=130)
    out = rep.sort_values("spearman_vs_label", key=abs, ascending=False).to_dict("records")
    (path("metrics") / "feature_signal.json").write_text(json.dumps(out, indent=2))
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
