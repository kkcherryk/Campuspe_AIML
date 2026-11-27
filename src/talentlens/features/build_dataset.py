"""Build the feature matrix for every pair (all splits) and for the external test set.

Run:  python -m talentlens.features.build_dataset
Steps:
  1. Calibrate the semantic skill threshold on TRAIN resumes      -> models/semantic_threshold.json
  2. Fit TF-IDF on TRAIN resumes + JDs only                       -> models/tfidf.joblib
  3. Parse + embed every unique resume and JD once (cached)       -> data/processed/emb_cache.pkl
  4. Ledger + features for every pair                             -> data/processed/features.parquet
                                                                     data/processed/features_external.parquet
  5. A few worked examples for the docs                           -> reports/examples/feature_examples.json
"""
from __future__ import annotations

import json
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from talentlens.config import ROOT, load_config, path
from talentlens.features.ledger import build_ledger
from talentlens.features.pair_features import FEATURES, compute_features, ledger_summary
from talentlens.features.profiles import build_jd_profile, build_resume_profile
from talentlens.nlp.semantic import Embedder, calibrate, skill_threshold

TFIDF_PATH = ROOT / "models" / "tfidf.joblib"


def fit_tfidf(train: pd.DataFrame) -> TfidfVectorizer:
    docs = pd.concat([train.drop_duplicates("resume_id")["resume"], train.drop_duplicates("jd_id")["jd"]])
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_features=50_000)
    vec.fit(docs)
    TFIDF_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(vec, TFIDF_PATH)
    return vec


def featurize(df: pd.DataFrame, emb: Embedder, tfidf, thr: float, keep_examples: int = 0) -> tuple[pd.DataFrame, list]:
    r_profiles = {rid: build_resume_profile(t, emb) for rid, t in df.drop_duplicates("rid")[["rid", "resume"]].itertuples(index=False)}
    j_profiles = {jid: build_jd_profile(t, emb) for jid, t in df.drop_duplicates("jid")[["jid", "jd"]].itertuples(index=False)}
    rows, examples = [], []
    for rec in df.itertuples(index=False):
        r, j = r_profiles[rec.rid], j_profiles[rec.jid]
        led = build_ledger(r, j, thr)
        feats = compute_features(r, j, led, tfidf)
        rows.append({**feats, **ledger_summary(led), "r_family": r.family, "j_family": j.family})
        if len(examples) < keep_examples and getattr(rec, "label", None) not in {e["label"] for e in examples}:
            examples.append({"label": rec.label, "jd_title": j.req.title, "features": {k: (round(v, 3) if v == v else None) for k, v in feats.items()},
                             "ledger": [{**i.to_dict(), "evidence": i.evidence[:120], "jd_evidence": i.jd_evidence[:120]} for i in led]})
    return pd.DataFrame(rows, index=df.index), examples


def main() -> None:
    cfg = load_config()
    t0 = time.time()
    print("calibrating semantic threshold ...")
    cal = calibrate()
    print(json.dumps(cal))
    thr = skill_threshold()

    df = pd.read_parquet(path("processed") / "pairs_split.parquet")
    tfidf = fit_tfidf(df[df.split == "train"])
    emb = Embedder(path("processed") / "emb_cache.pkl")

    df = df.assign(rid=df["resume_id"], jid=df["jd_id"])
    feats, examples = featurize(df, emb, tfidf, thr, keep_examples=3)
    keep = ["pair_id", "resume_id", "jd_id", "resume_group", "jd_group", "label", "y", "split", "split_strict", "split_random"]
    out = pd.concat([df[keep], feats], axis=1)
    out.to_parquet(path("processed") / "features.parquet", index=False)
    print(f"primary: {len(out)} pairs, {len(FEATURES)} features ({time.time() - t0:.0f}s)")

    ext = pd.read_parquet(path("processed") / "external_pairs.parquet").reset_index(drop=True)
    ext = ext.assign(rid=ext["resume"].map(hash), jid=ext["jd"].map(hash), label=None)
    ef, _ = featurize(ext, emb, tfidf, thr)
    pd.concat([ext[["file", "relation", "gpt_score"]], ef], axis=1).to_parquet(path("processed") / "features_external.parquet", index=False)
    print(f"external: {len(ext)} pairs ({time.time() - t0:.0f}s)")
    emb.save()

    ex_dir = ROOT / "reports" / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    (ex_dir / "feature_examples.json").write_text(json.dumps(examples, indent=2, default=str))

    summary = {"n_features": len(FEATURES), "semantic_threshold": cal, "seed": cfg["seed"],
               "missing_rate_train": out[out.split == "train"][FEATURES].isna().mean().round(3).to_dict(),
               "ledger_status_means_by_label_train": out[out.split == "train"].groupby("label")[
                   ["n_matched", "n_not_found", "n_missing_info", "n_confirmed_mismatch"]].mean().round(2).to_dict("index"),
               "runtime_seconds": round(time.time() - t0, 1)}
    (path("metrics") / "features_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["ledger_status_means_by_label_train"], indent=1))


if __name__ == "__main__":
    main()
