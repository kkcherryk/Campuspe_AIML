"""Store the resume x JD embedding interaction (384 floats) for every pair, aligned with the
feature tables. Re-uses the embedding cache from build_dataset, so it only re-parses text.

Run:  python -m talentlens.features.build_embeddings
Output: data/processed/pair_emb.parquet (pair_id + emb_0..emb_383)
        data/processed/pair_emb_external.parquet (file + emb_*)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from talentlens.config import path
from talentlens.features.pair_features import EMB_FEATURES, embedding_interaction
from talentlens.features.profiles import build_jd_profile, build_resume_profile
from talentlens.nlp.semantic import Embedder


def _interactions(df: pd.DataFrame, rid: str, jid: str, emb: Embedder) -> np.ndarray:
    R = {k: build_resume_profile(t, emb) for k, t in df.drop_duplicates(rid)[[rid, "resume"]].itertuples(index=False)}
    J = {k: build_jd_profile(t, emb) for k, t in df.drop_duplicates(jid)[[jid, "jd"]].itertuples(index=False)}
    return np.stack([embedding_interaction(R[a], J[b]) for a, b in zip(df[rid], df[jid])])


def main() -> None:
    t0 = time.time()
    emb = Embedder(path("processed") / "emb_cache.pkl")
    pairs = pd.read_parquet(path("processed") / "pairs_split.parquet")
    feats = pd.read_parquet(path("processed") / "features.parquet", columns=["pair_id"])
    pairs = pairs.set_index("pair_id").loc[feats["pair_id"]].reset_index()
    E = _interactions(pairs, "resume_id", "jd_id", emb)
    out = pd.DataFrame(E, columns=EMB_FEATURES)
    out.insert(0, "pair_id", pairs["pair_id"].to_numpy())
    out.to_parquet(path("processed") / "pair_emb.parquet", index=False)
    print(f"primary {E.shape} ({time.time() - t0:.0f}s)")

    ext = pd.read_parquet(path("processed") / "external_pairs.parquet").reset_index(drop=True)
    ext = ext.assign(rid=ext["resume"].map(hash), jid=ext["jd"].map(hash))
    Ee = _interactions(ext, "rid", "jid", emb)
    eo = pd.DataFrame(Ee, columns=EMB_FEATURES)
    eo.insert(0, "file", ext["file"].to_numpy())
    eo.to_parquet(path("processed") / "pair_emb_external.parquet", index=False)
    emb.save()
    print(f"external {Ee.shape} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
