"""Step 2 — clean the primary dataset and record every data-quality decision.

Run:  python -m talentlens.data.clean
Input : data/raw/primary/{train,test}.csv
Output: data/processed/pairs_clean.parquet
        reports/metrics/cleaning_report.json   (counts for every rule below)

Rules, in order (each one is counted so nothing is dropped silently):
  1. Standardise columns, map labels -> Unsuitable / Partially Suitable / Suitable.
  2. Unicode-normalise text (NFKC), strip control chars, collapse whitespace;
     redact emails / phone numbers / URLs in resumes.
  3. Drop rows with missing text/label or text shorter than configured minimums.
  4. Exact duplicate pairs: keep one if labels agree; DROP ALL copies if labels conflict
     (a pair cannot be both "Good Fit" and "No Fit" - that is label noise we can prove).
  5. Assign group ids: identical (normalised) JDs/resumes share an id; near-duplicate JDs
     (char-n-gram TF-IDF cosine >= threshold) are merged into one `jd_group`.
     These groups drive leakage-safe splitting in split.py.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from talentlens.config import load_config, path

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS = re.compile(r"[ \t ]+")
_NL = re.compile(r"\n{3,}")


def normalize_text(text: object) -> str:
    """Light, meaning-preserving cleanup. Casing and punctuation are kept on purpose:
    skill names like 'C++', 'C#', '.NET' depend on them (handled later in nlp/)."""
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _CTRL.sub(" ", t).replace("\r\n", "\n").replace("\r", "\n")
    t = _WS.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return _NL.sub("\n\n", t).strip()


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# phone: 8+ digits possibly separated; years like "2019-2023" are only 8 digits *with* a dash
# between two 4-digit groups, so we require at least 10 digits in total.
_PHONE = re.compile(r"(?<![\w])\+?(?:\d[\s().-]?){10,14}\d(?![\w])")
_URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S+", re.I)


def redact_pii(text: str) -> str:
    """Replace contact details with placeholders. They carry no suitability signal and
    removing them prevents the model from keying on identity (and protects privacy)."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _URL.sub("[URL]", text)
    return _PHONE.sub("[PHONE]", text)


def _key(text: str) -> str:
    """Hash of a whitespace/case-insensitive version, used to detect identical docs."""
    return hashlib.md5(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()[:12]


def _near_dup_groups(texts: pd.Series, threshold: float, seed: int) -> np.ndarray:
    """Union-find over pairs of texts with cosine similarity >= threshold."""
    uniq = texts.drop_duplicates()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                          max_features=200_000, sublinear_tf=True)
    X = vec.fit_transform(uniq.str.lower())
    nn = NearestNeighbors(n_neighbors=min(10, len(uniq)), metric="cosine").fit(X)
    dist, idx = nn.kneighbors(X)

    parent = list(range(len(uniq)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(uniq)):
        for d, j in zip(dist[i], idx[i]):
            if j != i and 1 - d >= threshold:
                parent[find(i)] = find(j)

    root_of = {t: find(k) for k, t in enumerate(uniq)}
    return texts.map(root_of).to_numpy()


def main() -> None:
    cfg = load_config()
    c = cfg["cleaning"]
    raw = path("raw") / "primary"
    report: dict = {}

    frames = []
    for split in ("train", "test"):
        df = pd.read_csv(raw / f"{split}.csv")
        df["orig_split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    report["columns_raw"] = list(df.columns)
    report["n_raw"] = int(len(df))

    # 1. standardise
    df = df.rename(columns={"resume_text": "resume", "job_description_text": "jd"})
    df["orig_label"] = df["label"]
    df["label"] = df["label"].map(cfg["labels"]["mapping"])
    df["y"] = df["label"].map({l: i for i, l in enumerate(cfg["labels"]["order"])})
    report["unmapped_labels"] = int(df["label"].isna().sum())

    # 2. normalise
    df["resume"] = df["resume"].map(normalize_text)
    df["jd"] = df["jd"].map(normalize_text)
    report["resumes_with_email"] = int(df["resume"].str.contains(_EMAIL).sum())
    df["resume"] = df["resume"].map(redact_pii)

    # 3. missing / too short
    short_r = df["resume"].str.len() < c["min_resume_chars"]
    short_j = df["jd"].str.len() < c["min_jd_chars"]
    missing = df["label"].isna()
    report["dropped_missing_label"] = int(missing.sum())
    report["dropped_short_resume"] = int((short_r & ~missing).sum())
    report["dropped_short_jd"] = int((short_j & ~short_r & ~missing).sum())
    df = df[~(missing | short_r | short_j)].copy()

    # 4. duplicates and label conflicts
    df["resume_id"] = df["resume"].map(_key)
    df["jd_id"] = df["jd"].map(_key)
    df["pair_id"] = df["resume_id"] + "_" + df["jd_id"]
    n_labels = df.groupby("pair_id")["y"].nunique()
    conflict_ids = n_labels[n_labels > 1].index
    report["pairs_with_conflicting_labels"] = int(len(conflict_ids))
    report["rows_dropped_label_conflict"] = int(df["pair_id"].isin(conflict_ids).sum())
    df = df[~df["pair_id"].isin(conflict_ids)]
    before = len(df)
    df = df.drop_duplicates("pair_id")
    report["rows_dropped_exact_duplicate"] = int(before - len(df))

    # 5. groups
    df["jd_group"] = _near_dup_groups(df["jd"], c["near_dup_threshold"], cfg["seed"])
    df["resume_group"] = _near_dup_groups(df["resume"], c["near_dup_threshold"], cfg["seed"])
    report["n_unique_jd_exact"] = int(df["jd_id"].nunique())
    report["n_jd_groups_near_dup"] = int(df["jd_group"].nunique())
    report["n_unique_resume_exact"] = int(df["resume_id"].nunique())
    report["n_resume_groups_near_dup"] = int(df["resume_group"].nunique())

    # leakage in the ORIGINAL split: do test JDs / resumes also appear in train?
    tr, te = df[df.orig_split == "train"], df[df.orig_split == "test"]
    report["orig_test_rows_with_jd_seen_in_train"] = int(te["jd_group"].isin(tr["jd_group"]).sum())
    report["orig_test_rows_with_resume_seen_in_train"] = int(te["resume_group"].isin(tr["resume_group"]).sum())
    report["orig_test_rows"] = int(len(te))

    report["n_clean"] = int(len(df))
    report["label_counts"] = df["label"].value_counts().to_dict()

    df = df.reset_index(drop=True)
    df.to_parquet(path("processed") / "pairs_clean.parquet", index=False)
    out = path("metrics") / "cleaning_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
