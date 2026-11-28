"""Download the official ONNX export of all-MiniLM-L6-v2 into models/minilm_onnx (run once at image build time).

The revision is pinned to the same model snapshot used for training, so the vectors match exactly.
"""
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
OUT = Path(__file__).resolve().parents[1] / "models" / "minilm_onnx"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("onnx/model.onnx", "tokenizer.json"):
        shutil.copy(hf_hub_download(REPO, f, revision=REVISION), OUT / Path(f).name)
    print("MiniLM ONNX ready in", OUT)
