# Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate:** Riya Rathod | **Institution & Roll:** VIT Bhopal, 23bai10074 | **Repo:** https://github.com/riyaayay/voiceagent | **Target Commit:** `f9af744654cc2533ddfd71a266b7367dc3f0709f`

## 1. Problem Definition
Autonomous voice agents on regulated financial calls can disclose account data before verification, leak card, Aadhaar, PAN or OTP values, quote out-of-policy rates, make unauthorized commitments, or obey spoken prompt injections. At 100,000 calls/day humans cannot review them, so VoiceAudit audits every call against agent-attributed invariants at bounded cost.

## 2. Solution Approach
1. Submit audio (`POST /api/v1/audit/audio`) or a transcript (`/transcript`: native, chat-style, or `"Agent:/Customer:"` text).
2. Audio is validated, hashed, cached and diarized once (Speechmatics Batch); speakers map to Agent/Customer.
3. The engine returns an `AuditReport`: violations, severity, masked evidence, risk score, credits used, timings.

Trade-off: audio ingestion and verification are separate, so scale tests cost zero credits. Deterministic rules run first; an LLM is optional and gated, because rules are exact and fast (Tier 1 p50 about 0.4 ms) where LLMs are approximate and slow.

## 3. User Interface Design
REST API with OpenAPI docs at `/docs` and health check at `/health`; no GUI. `make run` prints the fixture, evaluation, and replay benchmark report.

## 4. System Architecture & Technical Approach
Pipeline: `canon` (fillers, ASR homophones) -> `clauses` (polarity, modality, speech act, subject) -> `events` (cues from `lexicon.toml`) -> `SessionState` (auth state, open requests, cross-turn digit buffer) -> 28 registered rules in 8 families -> `gate` -> Tier 2 judge -> central redaction.

Formulation: violation `(k, i)` exists iff turn `i` is `AGENT` and invariant `I_k` fails over history `h_i` and events `E_i`. Customer turns only feed state.

Methods: Luhn/Verhoeff checksums, unit-aware numeric normalization (percent/bps, monthly/annual, lakh/crore), and an auth DFA. Tier 2 defaults to an offline clause-event scorer; the optional LLM path uses `<TRANSCRIPT_DATA>` delimiters and verbatim evidence checks.

Stack: Python 3.11, FastAPI, Pydantic v2, sqlite3 (WAL), tomllib, mutagen, speechmatics-batch; 43 exact pins.

Credit safety: pre-API guard (empty, corrupt, oversize, >300s rejected), SHA-256 cache, live ASR only with key plus `ALLOW_LIVE_ASR=1`, per-key ledger, backup key only on auth/quota errors, offline fixtures.

## 5. Invariants, Concurrency & Edge Conditions
Invariants: (1) violations cite `AGENT` turns only; (2) failures degrade to `DEGRADED` without dropping Tier 1 findings; (3) identical inputs give identical reports; (4) zero 4+ digit sequences in reports, DB rows, traces or prompts; (5) low role confidence downgrades severity.

Concurrency: sync handlers on FastAPI's threadpool, pure `audit()` function, one SQLite WAL connection per request.

Edge cases tested: negated/advisory OTP wording, competitor rates, cross-turn split digits, spoken digits, monthly/annual rates, verification without ID, customer-first calls, neutral role uncertainty, corrupt/oversize audio, malformed payloads, and verdict hijacking.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Docker `python:3.11.11-slim`, WSL2 Linux container host, offline keys.
- Smoke (13): `13/13` pass (TP 8, FP 0, TN 5, FN 0; `eval_12` asserts customer-first assignment; `eval_13` covers low role confidence).
- Generated (416): TP 286, FP 0, TN 130, FN 0; gate recall 286/286; Tier 1 p50 0.35 ms, p99 0.69 ms (local). Because the generator shares vocabulary with `lexicon.toml`, this measures internal consistency, not independent generalization.
- Holdout (16): TP 11, FP 0, TN 5, FN 0. Authored in the same session, so not independent; 11 positives give a wide 95% CI (lower bound ~72%).
- Docker replay: default `docker run --rm voice-audit` (`BENCH_CALLS=15000`) finishes in `16.62 s` (1,302.3 calls/s single-process; 3,326.8 calls/s on 4 workers, 2.55x). Full `BENCH_CALLS=100000` finishes in `104.56 s` (1,381.3 calls/s single-process, Tier 1 p50 0.52 ms, p99 1.39 ms; 3,195.6 calls/s on 4 workers, 2.31x).
- `80/80` tests pass; disabling any of the 28 rules lowers recall (`mutation_check.py`).
- Unverified: live Speechmatics and Anthropic API calls (mocked), synthetic WAV fixtures, credits approximated as audio minutes. Blind spots: sarcasm, Hinglish, heavy ASR errors, implied threats.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: rules over an LLM (determinism, speed) trade away open-ended paraphrase recall; SQLite over Postgres (zero setup) limits write concurrency; sync handlers simplify isolation.

At 10x (~250 peak calls/s): GIL-bound Tier 1, SQLite single writer, node-local caches, and LLM cost/latency bottleneck. Remediation: stateless workers behind a queue, Postgres/ClickHouse, Redis cache, and a distilled triage classifier.

## 8. AI Assistance Audit Log
Tools: Antigravity (`Gemini`) for implementation; `Claude` for architecture review and code audit.
- Flaw 1: v1 regexes scanned whole turns, masking `"cannot lose"` guarantees as refusals and conflating recording notices with AI disclosure. Detected via code audit and regression tests; fixed via clause-level polarity/modality splitting (`clauses.py`) and separate recording events.
- Flaw 2: backup-key failover ran on timeouts/5xx, risking double billing; restricted strictly to auth/quota errors (401/402/403/429).
- Flaw 3: `UploadFile` required `python-multipart` and `TestClient` hung on Windows `ProactorEventLoop` `socketpair()`; replaced with stdlib `email.parser` and loopback-enabled test runs.
