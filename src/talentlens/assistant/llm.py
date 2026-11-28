"""AI-written suggestions on top of the ML result (optional; needs an LLM API key).

The ML model stays the judge: the score and label come from predict() and are never sent back to or changed
by the LLM. The LLM only turns the checked evidence into advice, and every answer is filtered:

  1. De-identify: the name line, emails, phone numbers and links are removed before anything leaves the server.
  2. Ground: the LLM receives the evidence ledger (found / missing skills, experience, education) and a few
     resume lines, not the raw documents.
  3. Verify: gaps must be skills the ledger marked missing; a rewrite must start from a real resume line and
     may not add a missing skill (that would be inventing experience). Anything else is dropped.

Configuration (environment variables; a local .env file is read too, and is git-ignored):
  NVIDIA_API_KEY       key for NVIDIA's OpenAI-compatible API (build.nvidia.com)  - required
  PROFILOE_LLM_BASE    default https://integrate.api.nvidia.com/v1
  PROFILOE_LLM_MODEL   default: first available of MODELS below
No key, a timeout or a bad reply all return {"status": "unavailable"}; the app then shows its own advice.
"""
from __future__ import annotations

import json
import logging
import os
from difflib import SequenceMatcher
import re
import urllib.error
import urllib.request

from talentlens.api.report import candidate_name
from talentlens.config import ROOT

log = logging.getLogger("profiloe.ai")
# Models on NVIDIA's API that answer for this account (gemma-3 isn't enabled for it; qwen2.5-coder was retired
# in May 2026). They are reasoning models, so thinking is switched off below or they spend the budget on it.
MODELS = ["nvidia/nemotron-3.5-lightning-30b-a3b", "minimaxai/minimax-m3.1-flash", "z-ai/glm-5.3-flash"]
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
DEFAULT_BASE = "https://integrate.api.nvidia.com/v1"
TIMEOUT = 60


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from ROOT/.env into os.environ (only keys that aren't already set)."""
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def configured() -> bool:
    return bool(os.environ.get("NVIDIA_API_KEY"))


# ---------------------------------------------------------------- de-identification
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")
_URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S*", re.I)


def redact(text: str, name: str | None = None) -> str:
    text = _URL.sub("[link]", _EMAIL.sub("[email]", text or ""))
    text = _PHONE.sub("[phone]", text)
    if name and name != "Candidate":
        text = re.sub(re.escape(name), "[name]", text, flags=re.I)
        for part in name.split():
            if len(part) > 2:
                text = re.sub(rf"\b{re.escape(part)}\b", "[name]", text)
    return text


def _resume_lines(resume: str, name: str) -> list[str]:
    """Content lines worth rewriting (bullets / sentences), de-identified, at most 25."""
    out = []
    for ln in redact(resume, name).splitlines():
        ln = ln.strip(" \t-*•·")
        if 25 <= len(ln) <= 220 and len(ln.split()) >= 5 and "[name]" not in ln:
            out.append(ln)
    return out[:25]


def _clean_requirement(r: dict) -> bool:
    """Drop fragments the JD parser sometimes produces ('Collect', 'Responsibilities:', '0-2 years')."""
    t = r["requirement"].strip()
    if r.get("type") != "unfamiliar":
        return True
    return 2 <= len(t.split()) <= 8 and not t.endswith(":") and not re.search(r"\byears?\b", t, re.I) \
        and not re.match(r"^(and|or|with|the)\b", t, re.I)


def facts(result: dict, resume: str) -> dict:
    """The only things the LLM sees."""
    name = candidate_name(resume)
    e, q = result["experience_assessment"], result["qualification_assessment"]
    miss = [m for m in result["missing_mandatory_requirements"] if m["type"] in ("skill", "unfamiliar") and _clean_requirement(m)]
    return {
        "job_title": result.get("meta", {}).get("job_title_guess") or "not stated",
        "ml_result": {"score_0_100": result["matching_score"], "label": result["suitability"]},
        "skills_found": [{"skill": m["requirement"], "importance": m["importance"],
                          "resume_line": redact(m.get("evidence_in_resume") or "", name)[:160]}
                         for m in result["matched_skills"]][:15],
        "must_have_missing": sorted({m["requirement"] for m in miss}),
        "nice_to_have_missing": sorted({m["requirement"] for m in result["missing_preferred_skills"] if _clean_requirement(m)}),
        "experience": {"required_years": e.get("required_years"), "candidate_years": e.get("candidate_years"), "status": e["status"]},
        "education": {"required": q.get("required_level"), "candidate": q.get("candidate_level"), "status": q["status"]},
        "resume_lines": _resume_lines(resume, name),
    }


SYSTEM = """/no_think
Answer directly with the JSON; do not think out loud. Keep every item short.
You are a careful career coach. You receive verified facts about one resume checked against one job.
Rules:
- Use ONLY the facts given. Never invent skills, employers, degrees or numbers.
- The score and label come from a separate ML model. Do not change, re-judge or argue with them.
- "gaps" may only name skills listed in must_have_missing or nice_to_have_missing.
- Give 2-3 "rewrites" and a 3-4 step "learning_plan" whenever resume_lines and missing skills allow it.
- "rewrites" must start from a sentence copied exactly from resume_lines. The improved version may only make that
  sentence clearer and stronger; if a number is unknown, write a placeholder like [X%]. Never add a skill from the missing lists.
- Write plain, friendly, specific English. One line per item.
Reply with JSON only, exactly this shape:
{"summary": "one sentence",
 "strengths": ["max 3 items"],
 "gaps": [{"skill": "...", "why": "one line: why it matters for this job"}],
 "suggestions": ["max 5 one-line actions, most important first"],
 "rewrites": [{"before": "exact resume line", "after": "improved line"}],
 "learning_plan": ["max 4 short steps"]}"""


def _call(messages: list[dict]) -> tuple[str, str]:
    base = os.environ.get("PROFILOE_LLM_BASE", DEFAULT_BASE).rstrip("/")
    key = os.environ["NVIDIA_API_KEY"]
    models = [os.environ["PROFILOE_LLM_MODEL"]] if os.environ.get("PROFILOE_LLM_MODEL") else MODELS
    last = None
    attempts = [(m, extra) for m in models for extra in (NO_THINKING, {})]  # retry plainly if a model rejects the option
    tried_plain = set()
    for model, extra in attempts:
        if not extra and model not in tried_plain:
            continue  # only fall back to the plain request when the no-thinking one was rejected (HTTP 400/422)
        body = json.dumps({"model": model, "messages": messages, "temperature": 0.2, "top_p": 0.7,
                           "max_tokens": 3000, "stream": False, **extra}).encode()
        req = urllib.request.Request(f"{base}/chat/completions", body,
                                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                data = json.loads(r.read())
            content = (data["choices"][0]["message"].get("content") or "")
            if _parse(content):
                return content, model
            # reasoning models can spend the whole budget "thinking" and return no answer: try the next model
            last = f"no usable JSON from {model}"
            log.warning("AI: %s (finish=%s): %r", last, data["choices"][0].get("finish_reason"), content[:200])
        except urllib.error.HTTPError as err:
            last = f"HTTP {err.code} from {model}"
            log.warning("AI: %s: %s", last, err.read()[:200])
            if err.code in (401, 403):
                break  # bad key: other models won't help
            if err.code in (400, 422) and extra:
                tried_plain.add(model)  # the model doesn't accept chat_template_kwargs: retry it without
        except Exception as err:  # timeout, network
            last = f"{type(err).__name__} from {model}"
            log.warning("AI: %s", last)
    raise RuntimeError(last or "no model answered")


KEYS = {"summary", "strengths", "gaps", "suggestions", "rewrites", "learning_plan"}


def _parse(text: str) -> dict:
    """The JSON object in a reply: tolerates <think> blocks, code fences, a wrapper object and odd key case."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        try:  # common slip: trailing commas
            obj = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except json.JSONDecodeError:
            return {}
    if not isinstance(obj, dict):
        return {}
    obj = {str(k).strip().lower().replace(" ", "_"): v for k, v in obj.items()}
    if not KEYS & obj.keys():  # e.g. {"response": {...}}
        inner = next((v for v in obj.values() if isinstance(v, dict) and KEYS & {str(k).lower() for k in v}), None)
        obj = {str(k).lower(): v for k, v in inner.items()} if inner else {}
    return obj


def _strs(xs, n, maxlen=260) -> list[str]:
    return [str(x).strip()[:maxlen] for x in (xs or []) if isinstance(x, (str, int, float)) and str(x).strip()][:n]


def verify(raw: dict, f: dict) -> dict:
    """Keep only what the facts support."""
    missing = {s.lower(): s for s in f["must_have_missing"] + f["nice_to_have_missing"]}
    lines = f["resume_lines"]
    norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
    gaps = []
    for g in raw.get("gaps") or []:
        if isinstance(g, dict) and str(g.get("skill", "")).lower() in missing:
            gaps.append({"skill": missing[str(g["skill"]).lower()], "why": str(g.get("why", ""))[:220]})
    rewrites = []
    for r in raw.get("rewrites") or []:
        if not isinstance(r, dict):
            continue
        before, after = str(r.get("before", "")), str(r.get("after", ""))
        # the model may trim or lightly reword the line it quotes: accept the closest real resume line if it's
        # clearly the same sentence (>= 0.7 similar); a line that isn't in the resume is still rejected
        scored = [(SequenceMatcher(None, norm(before), norm(ln)).ratio(), ln) for ln in lines if norm(before)]
        best = max(scored, default=(0, None))
        src = best[1] if best[0] >= 0.7 or (norm(before) and any(norm(before) in norm(ln) for ln in lines)) else None
        if src is None and norm(before):
            src = next((ln for ln in lines if norm(before) in norm(ln)), None)
        invents = any(re.search(rf"\b{re.escape(s)}\b", after, re.I) and not re.search(rf"\b{re.escape(s)}\b", src or "", re.I)
                      for s in missing.values())
        if src and after and not invents and norm(after) != norm(src):
            rewrites.append({"before": src[:220], "after": after[:260]})
    return {"summary": str(raw.get("summary", ""))[:300], "strengths": _strs(raw.get("strengths"), 3),
            "gaps": gaps[:6], "suggestions": _strs(raw.get("suggestions"), 5), "rewrites": rewrites[:3],
            "learning_plan": _strs(raw.get("learning_plan"), 4)}


def ai_suggestions(result: dict, resume: str) -> dict:
    if result.get("status") != "ok":
        return {"status": "unavailable", "reason": "The resume or job description couldn't be scored."}
    if not configured():
        return {"status": "unavailable", "reason": "AI suggestions aren't switched on for this server (no API key)."}
    f = facts(result, resume)
    try:
        text, model = _call([{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": "Facts:\n" + json.dumps(f, ensure_ascii=False, indent=1)}])
        raw = _parse(text)
        out = verify(raw, f)
        if not (out["summary"] or out["suggestions"] or out["gaps"]):
            log.warning("AI: reply from %s had no usable fields (keys=%s): %r", model, sorted(raw), text[:300])
    except Exception as err:
        return {"status": "unavailable", "reason": f"The AI service didn't answer ({str(err)[:80]}). Showing the built-in advice instead."}
    if not (out["summary"] or out["suggestions"] or out["gaps"]):
        return {"status": "unavailable", "reason": "The AI reply couldn't be used. Showing the built-in advice instead."}
    return {"status": "ok", "model": model, **out,
            "note": "Written by an AI from the checked evidence. The score comes from the ML model and isn't changed by it."}
