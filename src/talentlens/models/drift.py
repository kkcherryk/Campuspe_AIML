"""Data drift: how far each model feature has moved from the training data (PSI).

    python -m talentlens.models.drift

PSI (population stability index) compares a feature's histogram with the training one. Bins are training
quantiles; missing values get their own bin, because "not stated" is information here.
Usual reading: < 0.10 stable, 0.10-0.25 moderate, > 0.25 major. A sample of m rows gives roughly
(bins - 1) * (1/n + 1/m) even with no drift, reported as noise_floor.

This is an offline check of two fixed datasets, not live monitoring. A large PSI shows the inputs differ; it
doesn't by itself prove that the difference caused a lower score.
Writes reports/metrics/drift.json and reports/figures/10_drift.png.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from talentlens.config import ROOT, path
from talentlens.inference.explain import FEATURES

BINS, STABLE, MAJOR = 10, 0.10, 0.25


def psi(ref, cur, bins: int = BINS) -> float:
    ref, cur = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    r, c = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    values = np.unique(r)
    if len(values) <= bins:  # discrete or binary feature: cut midway between its values
        cuts = (values[:-1] + values[1:]) / 2
    else:
        cuts = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))

    def share(x, n_missing):
        counts = np.bincount(np.digitize(x, cuts), minlength=len(cuts) + 1)
        p = np.append(counts, n_missing) / (len(x) + n_missing)
        return np.clip(p, 1e-4, None)  # an empty bin must not give log(0)

    p, q = share(r, len(ref) - len(r)), share(c, len(cur) - len(c))
    return float(np.sum((q - p) * np.log(q / p)))


def compare(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    scores = {f: round(psi(ref[f], cur[f]), 4) for f in FEATURES}
    v = list(scores.values())
    return {"n": len(cur), "noise_floor": round(BINS * (1 / len(ref) + 1 / len(cur)), 4),
            "stable": sum(x < STABLE for x in v), "moderate": sum(STABLE <= x <= MAJOR for x in v),
            "major": sum(x > MAJOR for x in v), "median_psi": round(float(np.median(v)), 4), "psi": scores}


def plot(out: dict, dest) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = sorted(FEATURES, key=lambda f: out["external"]["psi"][f])[-12:]
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(9, 6.4), facecolor="white")
    for key, off, col, name in (("external", .19, "#eb6834", "External dataset"), ("test", -.19, "#2a78d6", "Test set (unseen jobs)")):
        vals = [out[key]["psi"][f] for f in top]
        ax.barh(y + off, vals, height=.34, color=col, label=name)
        if key == "external":
            for yy, v in zip(y + off, vals):
                ax.text(v, yy, f" {v:.2f}", va="center", fontsize=8, color="#333")
    ax.axvline(MAJOR, color="#777", lw=1, ls="--")
    ax.text(MAJOR, len(top) - .35, " major drift (0.25)", fontsize=8, color="#555")
    ax.set_yticks(y, top, fontsize=8.5)
    ax.set_xlabel("PSI against the training data (0 = same distribution)")
    ax.set_title("The 12 model features that moved most", loc="left", fontsize=12, pad=16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)


def main() -> dict:
    feats = pd.read_parquet(path("processed") / "features.parquet")
    ext = pd.read_parquet(path("processed") / "features_external.parquet")
    ref = feats[feats["split"] == "train"]
    out = {"reference": {"split": "train", "n": len(ref)}, "thresholds": {"stable": STABLE, "major": MAJOR},
           "test": compare(ref, feats[feats["split"] == "test"]), "external": compare(ref, ext)}
    (ROOT / "reports/metrics/drift.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    plot(out, ROOT / "reports/figures/10_drift.png")
    return out


if __name__ == "__main__":
    o = main()
    for k in ("test", "external"):
        print(k, {a: b for a, b in o[k].items() if a != "psi"})
    print(sorted(o["external"]["psi"].items(), key=lambda t: -t[1])[:8])
