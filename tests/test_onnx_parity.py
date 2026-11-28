"""The deployed server runs MiniLM on ONNX Runtime; training used sentence-transformers (PyTorch).
These tests check that the two give the same vectors, so deployment can't change a prediction.
Skipped when the ONNX files aren't downloaded (run: python deploy/fetch_onnx.py)."""
import numpy as np
import pytest
import yaml

from talentlens.config import ROOT
from talentlens.nlp.semantic import MODEL_NAME, ONNX_DIR, OnnxMiniLM

pytestmark = pytest.mark.skipif(not (ONNX_DIR / "model.onnx").exists(), reason="ONNX MiniLM not downloaded")


def test_onnx_matches_sentence_transformers():
    st = pytest.importorskip("sentence_transformers")
    pairs = yaml.safe_load((ROOT / "data" / "challenge" / "pairs.yaml").read_text(encoding="utf-8"))
    long_text = " ".join(["Built data pipelines in Python and SQL for retail analytics."] * 80)  # > 256 tokens: truncation
    texts = ["ML", "Machine Learning", "cooking", long_text] + [p["resume"] for p in pairs.values()] + [p["jd"] for p in pairs.values()]
    a = st.SentenceTransformer(MODEL_NAME, device="cpu").encode(texts, normalize_embeddings=True)
    b = OnnxMiniLM().encode(texts)
    assert np.abs(a - b).max() < 1e-4
    assert np.allclose(np.linalg.norm(b, axis=1), 1, atol=1e-5)


def test_onnx_batching_does_not_change_vectors():
    m = OnnxMiniLM()
    texts = ["short", "a much longer sentence about Kubernetes, Docker and AWS deployments"]
    together = m.encode(texts)
    alone = np.vstack([m.encode([t]) for t in texts])
    assert np.abs(together - alone).max() < 1e-5
