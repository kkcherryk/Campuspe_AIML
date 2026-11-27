# Modules 5-7: conformal calibration, evaluation + error cases, explainability report, latency, tests.
# Needs the final model from Module 4 (scripts\run_module4.ps1).
$ErrorActionPreference = "Stop"
$env:TQDM_DISABLE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$py = ".\.venv\Scripts\python.exe"
& $py -m talentlens.models.conformal
& $py -m talentlens.models.evaluate
& $py -m talentlens.models.explain_report
& $py scripts\benchmark_latency.py
& $py -m pytest -q
