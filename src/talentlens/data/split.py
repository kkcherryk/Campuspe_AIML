"""Step 3 — leakage-safe train / validation / test split.

Run:  python -m talentlens.data.split
Input : data/processed/pairs_clean.parquet
Output: data/processed/pairs_split.parquet  (adds columns `split` and `split_random`)
        reports/metrics/split_report.json

Why not the dataset's own train/test split or a random split?
  The same job description (and often the same resume) appears in many rows. If a JD is in
  train AND test, the model can memorise that JD's typical label and look better than it is.
  CampusPe will test with *their own* unseen JDs and resumes, so our test set must contain
  JDs and resumes the model has never seen.

Strategy:
  Build a bipartite graph resume_group <-> jd_group (one edge per row). Rows in the same
  connected component share a resume or JD (directly or transitively), so a whole component
  must go to one side. If the graph has one giant component (too many shared docs),
  fall back to grouping by jd_group only and *report* the remaining resume overlap.

  Observed on this dataset: ONE giant component (350 JDs x 641 resumes, each reused 12-23x),
  so `split` is grouped by JD (0 test JDs in train) and we add `split_strict`:
  test = unseen resumes AND unseen JDs (mixed rows excluded) - the closest mirror of
  CampusPe's hidden evaluation. Used as the final generalization check.

  `split_random` (plain stratified random split, same proportions) is kept ONLY to measure
  how much leakage inflates scores in Module 4. It is never used for model selection.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from talentlens.config import load_config, path

TEST_FRACTION = 0.20  # -> 5 folds, one fold is test


def _components(df: pd.DataFrame) -> np.ndarray:
    r = pd.factorize(df["resume_group"])[0]
    j = pd.factorize(df["jd_group"])[0] + r.max() + 1
    n = j.max() + 1
    g = coo_matrix((np.ones(len(df)), (r, j)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels[r]


def _group_split(df: pd.DataFrame, groups: np.ndarray, seed: int, val_frac: float) -> pd.Series:
    y = df["y"].to_numpy()
    split = pd.Series("train", index=df.index)

    sgkf = StratifiedGroupKFold(n_splits=round(1 / TEST_FRACTION), shuffle=True, random_state=seed)
    pool_idx, test_idx = next(sgkf.split(df, y, groups))
    split.iloc[test_idx] = "test"

    n_val_folds = max(2, round(1 / val_frac))
    sgkf2 = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=seed + 1)
    _, val_rel = next(sgkf2.split(pool_idx, y[pool_idx], groups[pool_idx]))
    split.iloc[pool_idx[val_rel]] = "val"
    return split


def main() -> None:
    cfg = load_config()
    seed, val_frac = cfg["seed"], cfg["split"]["val_fraction"]
    df = pd.read_parquet(path("processed") / "pairs_clean.parquet")
    report: dict = {}

    comp = _components(df)
    sizes = pd.Series(comp).value_counts()
    report["n_components"] = int(len(sizes))
    report["largest_component_share"] = round(float(sizes.iloc[0] / len(df)), 4)

    if sizes.iloc[0] / len(df) <= 0.25:
        df["group"] = comp
        report["grouping"] = "connected components (no shared resume or JD across splits)"
    else:
        df["group"] = df["jd_group"]
        report["grouping"] = "jd_group (giant component found; resume overlap reported below)"

    df["split"] = _group_split(df, df["group"].to_numpy(), seed, val_frac)

    # random split with the same proportions, for the leakage experiment only
    idx_tr, idx_te = train_test_split(df.index, test_size=TEST_FRACTION, stratify=df["y"], random_state=seed)
    idx_tr, idx_va = train_test_split(idx_tr, test_size=val_frac, stratify=df.loc[idx_tr, "y"], random_state=seed)
    df["split_random"] = "train"
    df.loc[idx_va, "split_random"] = "val"
    df.loc[idx_te, "split_random"] = "test"

    # verify
    tr, te = df[df.split == "train"], df[df.split == "test"]
    report["counts"] = df["split"].value_counts().to_dict()
    report["label_share_by_split"] = (
        df.groupby("split")["label"].value_counts(normalize=True).round(3).unstack().to_dict("index")
    )
    report["test_jd_groups_seen_in_train"] = int(te["jd_group"].isin(tr["jd_group"]).sum())
    report["test_resume_groups_seen_in_train"] = int(te["resume_group"].isin(tr["resume_group"]).sum())
    rtr, rte = df[df.split_random == "train"], df[df.split_random == "test"]
    report["RANDOM_split_test_rows_with_jd_seen_in_train"] = int(rte["jd_group"].isin(rtr["jd_group"]).sum())
    report["RANDOM_split_test_rows_with_resume_seen_in_train"] = int(rte["resume_group"].isin(rtr["resume_group"]).sum())

    # STRICT split: unseen resumes AND unseen JDs (mirrors CampusPe's hidden test).
    # Pick 25% of JD groups and 25% of resume groups. Rows whose JD and resume are both picked
    # -> strict test; rows with neither picked -> strict train; mixed rows are excluded.
    rng = np.random.default_rng(seed)
    jds, res = df["jd_group"].unique(), df["resume_group"].unique()
    test_jd = set(rng.choice(jds, size=round(0.25 * len(jds)), replace=False))
    test_res = set(rng.choice(res, size=round(0.25 * len(res)), replace=False))
    in_j, in_r = df["jd_group"].isin(test_jd), df["resume_group"].isin(test_res)
    df["split_strict"] = np.select([in_j & in_r, ~in_j & ~in_r], ["test", "train"], "excluded")
    report["strict_counts"] = df["split_strict"].value_counts().to_dict()
    report["strict_label_share"] = (
        df[df.split_strict != "excluded"].groupby("split_strict")["label"].value_counts(normalize=True).round(3).unstack().to_dict("index")
    )
    st_tr, st_te = df[df.split_strict == "train"], df[df.split_strict == "test"]
    report["strict_test_jd_seen_in_train"] = int(st_te["jd_group"].isin(st_tr["jd_group"]).sum())
    report["strict_test_resume_seen_in_train"] = int(st_te["resume_group"].isin(st_tr["resume_group"]).sum())

    df.to_parquet(path("processed") / "pairs_split.parquet", index=False)
    (path("metrics") / "split_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
