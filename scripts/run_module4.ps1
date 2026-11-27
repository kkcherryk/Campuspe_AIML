# Module 4: tune/compare models, calibrate + save the final model, then run all experiments.
# Needs Module 3 features (data/processed/features.parquet). About 20 minutes on a laptop CPU.
$ErrorActionPreference = "Stop"
$env:TQDM_DISABLE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force experiments | Out-Null
& $py -m talentlens.models.train
& $py -m talentlens.models.experiments
