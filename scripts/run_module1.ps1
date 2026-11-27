# Module 1: reproduce the full dataset preparation from scratch.
# Usage (from repo root):  .\scripts\run_module1.ps1
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
& $py -m talentlens.data.download
& $py -m talentlens.data.clean
& $py -m talentlens.data.split
& $py -m talentlens.data.label_audit
& $py -m talentlens.data.external
