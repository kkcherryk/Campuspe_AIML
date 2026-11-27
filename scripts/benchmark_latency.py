"""Measure predict() latency on real test-split pairs (CPU).

Run:  .venv\\Scripts\\python.exe scripts\\benchmark_latency.py
Writes reports/metrics/latency.json
"""
import json
import statistics
import time

import pandas as pd

from talentlens.config import path
from talentlens.inference.predict import predict, warm_up

t = time.perf_counter()
warm_up()
cold = time.perf_counter() - t

df = pd.read_parquet(path("processed") / "pairs_split.parquet")
sample = df[df.split == "test"].sample(40, random_state=0)
times = []
for r, j in zip(sample.resume, sample.jd):
    t = time.perf_counter()
    out = predict(r, j)
    times.append((time.perf_counter() - t) * 1000)
    assert out["status"] == "ok", out
times.sort()
res = {"model_load_and_warm_up_seconds": round(cold, 1), "n": len(times),
       "median_ms": round(statistics.median(times), 1), "p90_ms": round(times[int(0.9 * len(times)) - 1], 1),
       "max_ms": round(max(times), 1),
       "median_resume_chars": int(sample.resume.str.len().median()), "median_jd_chars": int(sample.jd.str.len().median()),
       "hardware": "laptop CPU, no GPU"}
(path("metrics") / "latency.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
