"""Step 1 — download raw datasets at pinned revisions (reproducible).

Run:  python -m talentlens.data.download
Output: data/raw/primary/{train,test}.csv, data/raw/external/*.json
"""
from __future__ import annotations

from huggingface_hub import hf_hub_download, snapshot_download

from talentlens.config import load_config, path


def main() -> None:
    cfg = load_config()["datasets"]
    raw = path("raw")

    p = cfg["primary"]
    for fname in p["files"]:
        out = hf_hub_download(
            repo_id=p["repo_id"], filename=fname, repo_type="dataset",
            revision=p["revision"], local_dir=raw / "primary",
        )
        print("primary  ->", out)

    e = cfg["external"]
    out = snapshot_download(
        repo_id=e["repo_id"], repo_type="dataset", revision=e["revision"],
        local_dir=raw / "external", allow_patterns=["*.json", "README.md"],
    )
    print("external ->", out)


if __name__ == "__main__":
    main()
