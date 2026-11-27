# Module 2: regenerate EDA figures, statistics and the executed notebook.
# Needs Module 1 outputs (run .\scripts\run_module1.ps1 first).
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
Remove-Item data\processed\eda_pairs_*.parquet -ErrorAction SilentlyContinue
& $py -m talentlens.eda.analysis
& $py scripts\make_eda_notebook.py
& $py -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_eda.ipynb --ExecutePreprocessor.timeout=600
