"""Package the Profiloe front end for Firebase Hosting, pointed at a separately hosted API (e.g. Azure).

    python deploy/firebase/build.py https://<your-backend-host>
    cd deploy/firebase && firebase deploy --only hosting

Copies ui/ into deploy/firebase/public (index.html at the root, assets under /static, like the API serves them)
and writes the backend URL into static/config.js. Nothing else changes: the page is the same one the API serves.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = Path(__file__).resolve().parent / "public"

if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].startswith("https://"):
        sys.exit("usage: python deploy/firebase/build.py https://<backend-url>")
    api = sys.argv[1].rstrip("/")
    if PUBLIC.exists():
        shutil.rmtree(PUBLIC)
    (PUBLIC / "static").mkdir(parents=True)
    shutil.copy(ROOT / "ui" / "index.html", PUBLIC / "index.html")
    for f in (ROOT / "ui").iterdir():
        if f.is_file() and f.name != "index.html":
            shutil.copy(f, PUBLIC / "static" / f.name)
    (PUBLIC / "static" / "config.js").write_text(f'window.PROFILOE_API = "{api}";\n', encoding="utf-8")
    print(f"Built {PUBLIC} -> API {api}")
