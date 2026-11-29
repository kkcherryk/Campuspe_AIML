# Module 8: the TalentLens assistant

The assistant answers questions about **one** resume, **one** job description and **its** prediction. It's built into the UI (the "Ask TalentLens" card) and available as `POST /api/ask`.

- Code: `src/talentlens/assistant/assistant.py`
- Tests: `tests/test_assistant.py`

## Rules it follows

| Requirement | How |
|---|---|
| **Grounded, no made-up candidate information** | Every sentence is built from `predict()` output, the evidence ledger, or quoted resume/JD text. No language model writes free text. |
| **Separate from the ML prediction** | It only *reads* the prediction. A test checks that score and label are identical before and after asking questions. |
| **Says when information is unavailable** | e.g. *"Your resume doesn't state years of experience or job dates, so it can't be checked (missing information, not a mismatch)."* |
| **No paid API** | Ask Profiloe runs on the server itself: MiniLM embeddings plus the project's own model. (The separate, optional AI suggestions do call NVIDIA's API; see the README.) |

### Why no LLM writes the answers

A local LLM (Ollama with `qwen2.5:1.5b`) is installed on the development machine, and I considered using it. I decided against letting it generate answers:
- Models that small readily invent details ("you have 3 years of Kubernetes"), which the assignment explicitly forbids.
- A 1.5B model on CPU takes several seconds per answer.
- Templates filled from verified data are less fluent, but every claim can be traced.

This trade-off is deliberate. An LLM could later be used *only* to rephrase an already-grounded answer, with a check that no new facts were added.

## How a question is answered

1. **Understand the question (ML).** The question is embedded with MiniLM and compared with the centroid of example questions for 11 intents:
   - why this score / why this label
   - missing skills / matched skills
   - how to improve / what to learn first
   - experience / education
   - interview questions / explain the job
   - "is X in my resume?"

   A few keyword rules run first for clear-cut cases (e.g. "interview").
2. **Build the answer from data** for that intent:
   - **Why this score:** the score formula with the actual probabilities, the exact Shapley contribution of each feature group, the top single drivers, and what the score band meant on unseen JDs.
   - **Improve / learn first:** for each missing mandatory skill, a **what-if** check. The model is re-run on a *copy* of the resume with that skill added, and the score change is reported (e.g. "Microservices: +2.4 points"). The answer always adds *"only if you genuinely have them"*.
   - **Interview questions:** built only from the job's stated requirements (matched skills, missing skills, the experience requirement, quoted responsibility lines).
   - **Explain the job:** extracted must-haves, nice-to-haves, years, degree and responsibility sentences, with the note *"nothing is added"*.
   - **"Is X in my resume?":** semantic retrieval over resume chunks, quoting the closest lines.
3. **Not sure what's being asked?** If similarity to every intent is below 0.45, it falls back to quoting the most relevant resume/JD lines, or says it can only answer about this resume, job and prediction (e.g. for "what's the weather?").

## How well it understands questions

I wrote 33 questions (3 per intent) worded differently from the examples the classifier uses (`data/challenge/assistant_questions.yaml`).

| | Accuracy |
|---|---|
| **First run (genuinely held out)** | **28 / 33 = 84.8%** |
| after fixing two keyword rules the errors exposed | 30 / 33 = 90.9% (no longer held out) |
| the 8 example questions from the assignment | 8 / 8 |

The two fixes:
1. *"Did I mention **machine learning** projects?"* was routed to "what to learn", because the keyword "learn" matched inside "machine learning".
2. "Do I have X?" questions are now treated as evidence lookups.

Remaining confusions are between neighbouring intents, e.g. "reason for this verdict" → *why this score* instead of *why this label*. Both answers are still relevant.

Numbers: `reports/metrics/assistant_intent_eval.json`.

## Tests (`tests/test_assistant.py`)

- The assignment's 8 example questions (plus the "machine learning" case) go to the right intent.
- **Asking questions never changes the prediction.**
- The missing-skills answer names **only** requirements that are really missing.
- The score explanation quotes the real score.
- Unavailable information is stated as such.
- Off-topic questions don't produce invented answers.
- Improvement advice always warns against adding untrue skills.
- Empty inputs and empty questions are handled.

## Limitations

- **Template answers.** They're accurate but less natural than an LLM's.
- **One question at a time.** No conversation memory ("and what about Docker?" isn't understood).
- **English only.** Intent understanding relies on MiniLM.
- **What-if estimates are approximate.** They show how *this model* reacts to adding a skill line, not how a recruiter would.
