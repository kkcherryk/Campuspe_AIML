"""Prometheus metrics: aggregate counts and timings only. No resume, job or user data is ever recorded.

Counters live in memory, so a restart (or a free instance going to sleep) resets them.
"""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

REGISTRY = CollectorRegistry()
REQUESTS = Counter("profiloe_requests", "API requests", ["route", "status"], registry=REGISTRY)
SECONDS = Histogram("profiloe_request_seconds", "API request time", ["route"], registry=REGISTRY,
                    buckets=(.1, .25, .5, 1, 2.5, 5, 10, 20, 40, 80, 160))
PREDICTIONS = Counter("profiloe_predictions", "Predictions by label", ["label"], registry=REGISTRY)
ERRORS = Counter("profiloe_input_errors", "Inputs that could not be scored, by error code", ["code"], registry=REGISTRY)
SCORES = Histogram("profiloe_score", "Matching scores", registry=REGISTRY, buckets=tuple(range(10, 101, 10)))


def observe_prediction(result: dict) -> dict:
    if result.get("status") == "ok":
        PREDICTIONS.labels(result["suitability"]).inc()
        SCORES.observe(result["matching_score"])
    else:
        ERRORS.labels(result.get("error", {}).get("code", "UNKNOWN")).inc()
    return result


def render() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
