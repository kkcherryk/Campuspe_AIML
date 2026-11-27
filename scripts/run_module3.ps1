# Module 3: calibrate the semantic threshold, build features for every pair, write the feature report.
# Needs Module 1 outputs. First run downloads the MiniLM model (~80 MB) from Hugging Face.
$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TQDM_DISABLE = "1"
$py = ".\.venv\Scripts\python.exe"
& $py -m talentlens.features.build_dataset
& $py -m talentlens.features.report
& $py -m pytest -q tests/test_nlp_pipeline.py tests/test_extractors.py
