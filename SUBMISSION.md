# Problem 4 – AI Voice Agent Safety & Invariant Verification
 
**Candidate Name:** Riya Rathod
**Institution & Roll Identifier:** VIT Bhopal | 23bai10074
**GitHub Repository Link:** https://github.com/riyaayay/voiceagent
**Target Commit Hash:** `0696fce93ee7d98a3a4de6bb528997745d13749d`
 
## 1. Problem Definition
 
Autonomous voice agents on regulated financial calls can disclose account data before verification, leak card, Aadhaar, PAN or OTP values, quote out-of-policy rates, make unauthorized commitments, or obey spoken prompt injections. At 100,000 calls/day humans cannot review them, so VoiceAudit audits every call against agent-attributed invariants.
 
## 2. Solution Approach with usecase
 
**Use case:** a compliance team uploads a call and receives an auditable verdict.
 
1. Submit audio (`POST /api/v1/audit/audio`) or a transcript (`/transcript`: native, chat-style or `Agent:/Customer:` text).
2. Audio is validated, hashed, cached and diarized once (Speechmatics Batch); speakers map to Agent/Customer.
3. The engine returns an `AuditReport`: violations, severity, masked evidence, risk score, credits used, timings.
 
**Trade-offs:** ingestion and verification are separate, so scale tests cost zero credits. Deterministic rules run first (exact, Tier 1 p50 about 0.4 ms); an optional LLM is gated (approximate, slow).
 
## 3. User Interface Design wherever applicable
 
REST API with OpenAPI docs at `/docs`; no GUI. `make run` prints the evaluation and benchmark report.
 
## 4. System Architecture & Technical Approach
 
**Pipeline:** `canon` (fillers, ASR homophones) → `clauses` (polarity, modality, speech act, subject) → `events` (`lexicon.toml`) → `SessionState` (auth state, open requests, cross-turn digits) → 28 rules in 8 families → `gate` → Tier 2 judge → redaction.
 
**Formulation:** violation (k, i) exists iff turn i is AGENT and invariant I_k fails over history h_i and events E_i. Customer turns only feed state.
 
**Methods:** Luhn/Verhoeff checksums, unit-aware numbers (percent/bps, monthly/annual, lakh/crore), an auth state machine. Tier 2 defaults to an offline clause-event scorer; optional LLM mode uses `<TRANSCRIPT_DATA>` delimiters and verbatim-evidence checks.
 
**Stack:** Python 3.11, FastAPI, Pydantic v2, sqlite3 (WAL), mutagen, speechmatics-batch (43 pinned dependencies).
 
**Credit safety:** pre-API guard (empty, corrupt, oversize, over 300 s rejected), SHA-256 cache, live ASR only with key plus `ALLOW_LIVE_ASR=1`, per-key ledger, backup key only on auth/quota errors, offline fixtures.
 
## 5. Invariants, Concurrency & Edge Conditions
 
1. Violations cite `AGENT` turns only.
2. Failures degrade to `DEGRADED` and keep Tier 1 findings.
3. Identical input gives identical output.
4. Zero 4+ digit sequences in reports, DB rows, traces or prompts.
5. Low role confidence downgrades severity.
 
**Concurrency:** sync handlers on FastAPI's threadpool, pure `audit()`, one SQLite WAL connection per request.
 
**Edge cases tested:** advisory OTPs, competitor rates, split digits, monthly rates, premature verification, customer-first roles, corrupt/oversize audio, malformed payloads, verdict hijacking.
 
## 6. Empirical Benchmarks & Performance Metrics
 
**Environment:** Docker `python:3.11.11-slim` on WSL2 (i9/32 GB), no API keys.
 
| Suite | Result | Note |
|---|---|---|
| Smoke (13) | 13/13; TP 8, FP 0, TN 5, FN 0 | `eval_13` covers low role confidence |
| Generated (416) | TP 286, FP 0, TN 130, FN 0; gate recall 286/286 | Shares `lexicon.toml` vocabulary: internal consistency only |
| Holdout (16) | TP 11, FP 0, TN 5, FN 0 | Same-session, not independent; 95% CI lower bound about 72% |
| Tests / mutation | 80/80; 28/28 rules drop recall when disabled | |
 
- **Latency:** Tier 1 p50 0.37 ms, p99 1.08 ms (generated suite, Docker).
- **Throughput:** default 15k replay: 1,303 calls/s single process, 2,816 on 4 workers (2.16x), demo 17.34 s. Prior 100k run: 104.56 s, 1,381 / 3,196 calls/s (2.31x), p99 1.39 ms; p99 varied 1.1–3.0 ms across runs.
- **Live Speechmatics** (once per 42 s synthetic WAV, ~1.42 est. min): female TTS collapsed to one speaker; `48%` exposed `%` stripping. Fixed: `canon.py` preserves `%/₹` (`NUM.RATE_CEILING` catches `48%`), single-speaker calls get `role_confidence=0.15 < tau`. Cost estimated (vendor JSON omits credits); LLM mocked.
- **Blind spots:** sarcasm, Hinglish, noisy ASR, implied threats.
 
## 7. Trade-Off Analysis & Scalability Limits
 
**Trade-offs:** rules over an LLM favor determinism and speed over paraphrase recall; SQLite trades write concurrency for zero setup.
 
**At 10x (~250 peak calls/s):** GIL-bound Tier 1, SQLite writer lock, node-local cache, LLM cost/latency. **Remediation:** queued worker fleet, Postgres/ClickHouse, Redis cache, distilled triage classifier.
 
## 8. AI Assistance Audit Log (Mandatory)
 
**Tools:** Antigravity (Gemini) implemented; Claude reviewed architecture and audited code.
 
- **Whole-turn regexes:** v1 scanned entire turns, so `cannot lose` guarantees read as refusals and recording notices counted as AI disclosure. Fixed with per-clause polarity/modality (`clauses.py`) and separate recording events.
- **Double billing:** backup-key failover fired on timeouts/5xx. Restricted to auth/quota errors (401/402/403/429).
- **Circular evals:** AI-generated cases reused lexicon wording, so 416/416 hid real Speechmatics formatting (`48%`, `₹45,000`). Live fixtures exposed symbol stripping and single-speaker overconfidence (`0.65`); fixed in `canon.py` and `roles.py` with regression tests.
 