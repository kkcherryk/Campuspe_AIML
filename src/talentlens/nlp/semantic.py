"""Semantic layer: sentence embeddings (all-MiniLM-L6-v2, CPU) for meaning-level matching.

Used for three things:
  1. Skill fallback: a JD skill / unfamiliar requirement not found by the taxonomy is compared with
     every resume chunk; if the best cosine >= a CALIBRATED threshold, it counts as a semantic match
     and the matching chunk is kept as evidence.
  2. Requirement coverage: each JD requirement sentence -> best matching resume chunk.
  3. Document/section similarity (resume summary+experience vs JD responsibilities+requirements).

Short skill names embed poorly ("ML" vs "Machine Learning" = 0.37, "ML" vs "cooking" = 0.27), which is
why the taxonomy is tried first and the embedding threshold is calibrated, not guessed.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from talentlens.config import ROOT, load_config, path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD_FILE = ROOT / "models" / "semantic_threshold.json"
DEFAULT_THRESHOLD = 0.60  # used only if calibration has not been run


ONNX_DIR = ROOT / "models" / "minilm_onnx"
MAX_TOKENS = 256  # all-MiniLM-L6-v2's max_seq_length in sentence-transformers


class OnnxMiniLM:
    """The same MiniLM model run with ONNX Runtime instead of PyTorch (about half the memory, no torch install).

    Reproduces sentence-transformers exactly: tokenise (truncate at 256), mean-pool over real tokens,
    L2-normalise. tests/test_onnx_parity.py checks both backends give the same vectors.
    """

    def __init__(self, folder: Path = ONNX_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        # Free servers have 512 MB. The default arena keeps the largest buffer it ever allocated, and
        # attention buffers grow with batch x tokens^2, so a long resume could push memory past 1 GB.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(MAX_TOKENS)

    MAX_BATCH = 16  # bounds peak memory whatever batch_size the caller asks for

    def encode(self, texts, batch_size: int = 64, normalize_embeddings: bool = True, **_) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        enc_all = self.tok.encode_batch(texts)
        order = np.argsort([len(e.ids) for e in enc_all], kind="stable")  # similar lengths together: less padding
        bs = max(1, min(batch_size, self.MAX_BATCH))
        result = np.zeros((len(texts), 384), dtype=np.float32)
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = [enc_all[j] for j in idx]
            n = max(len(e.ids) for e in enc)
            ids = np.array([e.ids + [0] * (n - len(e.ids)) for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask + [0] * (n - len(e.ids)) for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            m = mask[..., None].astype(np.float32)
            vec = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            if normalize_embeddings:
                vec /= np.clip(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12, None)
            result[idx] = vec
        return result


def backend() -> str:
    """'onnx' when TALENTLENS_EMBED_BACKEND=onnx (the deployed server), otherwise sentence-transformers."""
    import os

    return os.environ.get("TALENTLENS_EMBED_BACKEND", "torch").lower()


@lru_cache(maxsize=1)
def _model():
    if backend() == "onnx":
        return OnnxMiniLM()
    import logging

    logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu")


class Embedder:
    """Encodes text with an in-memory cache, optionally persisted to disk (for dataset builds)."""

    def __init__(self, cache_file: Path | None = None):
        self.cache_file = cache_file
        self.cache: dict[str, np.ndarray] = {}
        if cache_file and cache_file.exists():
            with open(cache_file, "rb") as f:
                self.cache = pickle.load(f)

    @staticmethod
    def _key(t: str) -> str:
        return hashlib.md5(t.encode("utf-8")).hexdigest()

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        keys = [self._key(t) for t in texts]
        todo = [(k, t) for k, t in dict(zip(keys, texts)).items() if k not in self.cache]
        if todo:
            vecs = _model().encode([t for _, t in todo], batch_size=batch_size, normalize_embeddings=True,
                                   show_progress_bar=len(todo) > 2000, convert_to_numpy=True)
            for (k, _), v in zip(todo, vecs):
                self.cache[k] = v.astype(np.float16)
        return np.stack([self.cache[k] for k in keys]).astype(np.float32)

    def save(self) -> None:
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, "wb") as f:
                pickle.dump(self.cache, f, protocol=pickle.HIGHEST_PROTOCOL)


@lru_cache(maxsize=1)
def default_embedder() -> Embedder:
    return Embedder()


def best_matches(queries: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each query vector: best cosine against candidates and its index (vectors are L2-normalised)."""
    if len(queries) == 0 or len(candidates) == 0:
        return np.zeros(len(queries)), np.full(len(queries), -1)
    sims = queries @ candidates.T
    idx = sims.argmax(axis=1)
    return sims[np.arange(len(queries)), idx], idx


def mean_vector(vecs: np.ndarray) -> np.ndarray:
    if len(vecs) == 0:
        return np.zeros(384, dtype=np.float32)
    v = vecs.mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def skill_threshold() -> float:
    if THRESHOLD_FILE.exists():
        return float(json.loads(THRESHOLD_FILE.read_text())["threshold"])
    return DEFAULT_THRESHOLD


# --------------------------------------------------------------------------- calibration
def calibrate(target_precision: float = 0.90, max_pairs: int = 3000) -> dict:
    """Pick the cosine threshold for 'skill semantically present in resume chunk'.

    Positives: (canonical skill name, a TRAIN resume chunk where the taxonomy found that skill through a
               DIFFERENT surface form) - e.g. "Machine Learning" vs a line saying "predictive modeling".
               This mimics the synonym case the semantic layer is meant to catch.
    Negatives: (canonical skill name, a TRAIN resume chunk with no skill from the same category).
    We choose the LOWEST threshold whose precision >= target, because claiming a skill the candidate
    doesn't have is worse than missing one (the assignment asks to minimise misleading predictions).
    """
    import pandas as pd
    from sklearn.metrics import precision_recall_curve

    from talentlens.nlp.taxonomy import get_matcher
    from talentlens.nlp.text_clean import chunks

    cfg = load_config()
    rng = random.Random(cfg["seed"])
    m = get_matcher()
    df = pd.read_parquet(path("processed") / "pairs_split.parquet")
    resumes = df[df.split == "train"].drop_duplicates("resume_id")["resume"].tolist()

    pos, neg_pool = [], []
    for r in resumes:
        for c in chunks(r):
            w = c.split()
            # same evidence rule as the ledger: no long sentences, no lone lowercase words
            if len(w) > 25 or (len(w) == 1 and not (w[0][:1].isupper() or any(ch.isdigit() for ch in w[0]))):
                continue
            found = m.extract(c)
            cats = {m.category(s) for s in found}
            for s, surfaces in found.items():
                if m.category(s) != "soft" and all(x.lower() != s.lower() for x in surfaces):
                    pos.append((s, c))
            neg_pool.append((c, cats))
    skills = [s for s in m.skills if m.category(s) != "soft"]
    by_cat: dict[str, list[str]] = {}
    for s in skills:
        by_cat.setdefault(m.category(s), []).append(s)
    # half easy negatives (other category), half HARD negatives: same category, different skill
    # (e.g. JD asks for Azure, the resume line mentions AWS) - the realistic false-positive case.
    easy, hard = [], []
    while len(easy) < len(pos):
        c, cats = rng.choice(neg_pool)
        s = rng.choice(skills)
        if m.category(s) not in cats:
            easy.append((s, c))
    pos_chunks = [(s, c) for s, c in pos]
    tries = 0
    while len(hard) < len(pos) and tries < len(pos) * 50:
        tries += 1
        s_true, c = rng.choice(pos_chunks)
        present = set(m.extract(c))
        cands = [x for x in by_cat[m.category(s_true)] if x not in present]
        if cands:
            hard.append((rng.choice(cands), c))
    neg = easy + hard
    rng.shuffle(pos)
    rng.shuffle(easy)
    rng.shuffle(hard)
    pos, easy, hard = pos[:max_pairs], easy[:max_pairs], hard[:max_pairs]
    neg = easy + hard

    emb = Embedder()
    def sims(pairs):
        a = emb.encode([p[0] for p in pairs])
        b = emb.encode([p[1] for p in pairs])
        return (a * b).sum(axis=1)
    sp, sn = sims(pos), sims(neg)
    sh = sn[len(easy):]  # hard negatives only
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    s = np.r_[sp, sn]
    prec, rec, thr = precision_recall_curve(y, s)
    ok = np.where(prec[:-1] >= target_precision)[0]
    i = ok[0] if len(ok) else len(thr) - 1
    result = {"threshold": round(float(thr[i]), 4), "precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4),
              "target_precision": target_precision, "n_pos": int(len(sp)), "n_neg": int(len(sn)),
              "n_hard_neg": int(len(sh)),
              "pos_median_cos": round(float(np.median(sp)), 4), "neg_median_cos": round(float(np.median(sn)), 4),
              "hard_neg_median_cos": round(float(np.median(sh)), 4),
              "hard_neg_false_positive_rate_at_threshold": round(float((sh >= thr[i]).mean()), 4),
              "note": "pos:neg = 1:2 (half same-category hard negatives) on TRAIN resumes; see semantic.calibrate()"}
    THRESHOLD_FILE.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_FILE.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(calibrate(), indent=2))
