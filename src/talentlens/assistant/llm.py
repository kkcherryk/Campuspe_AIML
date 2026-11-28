"""Optional AI learning tips for the skills a resume is missing. The ML score never depends on this.

Privacy by construction: the request to the LLM is built only from skill names in data/taxonomy/skills.yaml.
No resume text, job text, name, contact detail, employer, score or label is sent, so nothing has to be redacted.
Those names still reveal which skills one resume lacks, so the visitor must agree first.

Facts by construction: the summary, strengths and actions about the candidate are written by this file from the
ledger. The LLM only writes general tips about a missing skill. Those tips are NOT fact-checked; a filter drops
lines that talk about the candidate or contain figures or links, and the page labels the rest as AI-written.

Configuration (environment; a git-ignored .env is read too): NVIDIA_API_KEY (required), PROFILOE_LLM_BASE,
PROFILOE_LLM_MODEL, PROFILOE_AI_DAILY (default 100 calls per day for the whole server).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict, defaultdict, deque

from talentlens.config import ROOT
from talentlens.nlp.taxonomy import get_matcher

log = logging.getLogger("profiloe.ai")
# Models on NVIDIA's API that answered for this account. They are reasoning models, so thinking is switched off.
MODELS = ["nvidia/nemotron-3.5-lightning-30b-a3b", "minimaxai/minimax-m3.1-flash", "z-ai/glm-5.3-flash"]
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
DEFAULT_BASE = "https://integrate.api.nvidia.com/v1"
TIMEOUT = 60


def _load_dotenv() -> None:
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


# ------------------------------------------------ what may leave the server: dictionary skill names
def _dictionary(items) -> list[str]:
    known = get_matcher().skills
    return list(dict.fromkeys(m["requirement"] for m in items if m.get("type") == "skill" and m["requirement"] in known))


def missing_skills(result: dict) -> list[str]:
    return list(dict.fromkeys(_dictionary(result["missing_mandatory_requirements"])
                              + _dictionary(result["missing_preferred_skills"])))[:6]


SYSTEM = """/no_think
You write short, general learning tips about professional skills. You know nothing about the reader.
For each skill given, reply with why employers value it and two small practice steps.
Never describe the reader, their experience, employers, degrees or results. No numbers and no links.
Reply with JSON only: {"skills": [{"skill": "exact name given", "why": "one line", "steps": ["step", "step"]}]}"""


def build_messages(skills: list[str]) -> list[dict]:
    known = get_matcher().skills
    if any(s not in known for s in skills):
        raise ValueError("only dictionary skills may be sent")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps({"skills": skills})}]


def _parse(text: str) -> dict:
    """The JSON object in a reply: tolerates <think> blocks, code fences and trailing commas."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    for candidate in ([m.group(0), re.sub(r",\s*([}\]])", r"\1", m.group(0))] if m else []):
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) and isinstance(obj.get("skills"), list) else {}
        except json.JSONDecodeError:
            continue
    return {}


def _call(messages: list[dict]) -> tuple[str, str]:
    base = os.environ.get("PROFILOE_LLM_BASE", DEFAULT_BASE).rstrip("/")
    models = [os.environ["PROFILOE_LLM_MODEL"]] if os.environ.get("PROFILOE_LLM_MODEL") else MODELS
    headers = {"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}", "Content-Type": "application/json"}
    last = "no model answered"
    for model in models:
        for extra in (NO_THINKING, {}):  # the second, plain try only happens if the model rejects the option
            body = json.dumps({"model": model, "messages": messages, "temperature": 0.2, "top_p": 0.7,
                               "max_tokens": 2000, "stream": False, **extra}).encode()
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{base}/chat/completions", body, headers), timeout=TIMEOUT) as r:
                    content = json.loads(r.read())["choices"][0]["message"].get("content") or ""
                if _parse(content):
                    return content, model
                last = f"no usable JSON from {model}"
            except urllib.error.HTTPError as err:
                last = f"HTTP {err.code} from {model}"
                if err.code in (401, 403):
                    raise RuntimeError(last) from None
                if err.code in (400, 422) and extra:
                    continue
            except Exception as err:
                last = f"{type(err).__name__} from {model}"
            log.warning("AI: %s", last)  # never log request or reply content
            break
    raise RuntimeError(last)


# ------------------------------------------------ what may come back
_ABOUT_PERSON = re.compile(r"\byou(?:'ve|'re| have| had| are| were| led| built| worked| know| already)\b"
                           r"|\byour (?:resume|experience|background|degree|role|job|company|team|work|score|years)\b"
                           r"|\b(?:candidate|applicant|resume|ph\.?d|score|percent)\b", re.I)


def _tip(x, n: int = 200) -> str:
    x = " ".join(x.split()) if isinstance(x, str) else ""
    bad = not x or len(x) > n or _ABOUT_PERSON.search(x) or re.search(r"\d|%|https?:|www\.|[<>]", x)
    return "" if bad else x


def verify(raw: dict, missing: list[str]) -> list[dict]:
    names, out = {s.lower(): s for s in missing}, {}
    for g in raw.get("skills") or []:
        if not isinstance(g, dict):
            continue
        skill = names.get(str(g.get("skill", "")).lower())
        steps = g.get("steps") if isinstance(g.get("steps"), list) else []
        why, steps = _tip(g.get("why")), [t for t in map(_tip, steps) if t][:2]
        if skill and skill not in out and (why or steps):
            out[skill] = {"skill": skill, "why": why, "steps": steps}
    return list(out.values())


def own_words(result: dict) -> dict:
    """Everything said about the candidate: written here, from the ledger."""
    have, miss = _dictionary(result["matched_skills"]), missing_skills(result)
    e, q = result["experience_assessment"], result["qualification_assessment"]
    acts = [f"{s}: if you really have it, show it with one project; if not, plan to learn it." for s in miss[:4]]
    if e["status"] == "MISSING_INFO":
        acts.append("State your total years of experience and date each job.")
    if q["status"] == "MISSING_INFO":
        acts.append("Add an Education section.")
    return {"summary": f"Job skills found in the resume: {len(have)}. Missing skills listed here: {len(miss)}.",
            "strengths": have[:5], "suggestions": acts,
            "prompts": [f"Used {s} to [task] for [who], which led to [real result]." for s in have[:3]]}


# ------------------------------------------------ limits (in memory; reset on restart)
PER_VISITOR, WINDOW = 5, 3600
_lock, _visits, _day = threading.Lock(), defaultdict(deque), deque()


def allow(visitor: str) -> bool:
    """5 per visitor per hour, plus a server-wide daily cap (the real guard: a visitor address can be faked)."""
    now = time.time()
    with _lock:
        while _day and now - _day[0] > 86400:
            _day.popleft()
        for k in [k for k, v in _visits.items() if not v or now - v[-1] > WINDOW]:
            del _visits[k]
        v = _visits[visitor]
        while v and now - v[0] > WINDOW:
            v.popleft()
        if len(v) >= PER_VISITOR or len(_day) >= int(os.environ.get("PROFILOE_AI_DAILY", "100")):
            return False
        v.append(now)
        _day.append(now)
        return True


# Tips already shown, so the PDF prints what the server produced and never text sent by a browser.
# Keys are hashes and values are tips about dictionary skills: no resume text is kept here.
_tips: OrderedDict[str, list] = OrderedDict()


def _key(resume: str, jd: str) -> str:
    return hashlib.sha256(f"{resume}\0{jd}".encode()).hexdigest()


def tips_for_report(resume: str, jd: str) -> list[dict]:
    return _tips.get(_key(resume, jd), [])


def _no(reason: str) -> dict:
    return {"status": "unavailable", "reason": reason}


def ai_suggestions(result: dict, resume: str, jd: str, visitor: str = "", consent: bool = False) -> dict:
    if result.get("status") != "ok":
        return _no("The resume or job description couldn't be scored.")
    if not configured():
        return _no("AI suggestions aren't switched on for this server.")
    if consent is not True:
        return _no("Please tick the box to agree first.")
    miss, base = missing_skills(result), own_words(result)
    if not miss:
        return {"status": "ok", "model": None, **base, "gaps": [],
                "note": "No dictionary skills are missing, so nothing was sent to the AI."}
    if not allow(visitor):
        return _no("The limit for AI tips has been reached. Please try again later.")
    try:
        text, model = _call(build_messages(miss))
        gaps = verify(_parse(text), miss)
    except Exception as err:
        log.warning("AI: failed (%s)", type(err).__name__)
        return _no("The AI service didn't answer.")
    if not gaps:
        return _no("The AI reply couldn't be used.")
    with _lock:
        _tips[_key(resume, jd)] = gaps
        while len(_tips) > 200:
            _tips.popitem(last=False)
    return {"status": "ok", "model": model, **base, "gaps": gaps,
            "note": "Skill tips are AI-written general advice and may be wrong. Everything about this resume comes from the ledger."}
