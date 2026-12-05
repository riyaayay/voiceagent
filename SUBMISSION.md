# Problem 4 - AI Voice Agent Safety & Invariant Verification

**Name:** `Riya Rathod` | **College & Roll Number:** `VIT Bhopal` / `23bai10074` | **GitHub Repo:** `https://github.com/riyaayay/voiceagent` | **Target Commit:** `https://github.com/riyaayay/voiceagent`

## 1. Problem & Approach
Voice agents operating in regulated financial workflows risk disclosing account data before verification, leaking Luhn-valid/unverified cards, Aadhaar, PAN, or OTPs, quoting unlawful rates or amounts, making unauthorized commitments, or complying with spoken prompt injections. VoiceAudit separates credit-bearing ASR ingestion from pure, deterministic verification so all safety invariants execute offline at sub-millisecond Tier 1 latency.

## 2. Architecture & Credit Protection
Audio uploads (`POST /api/v1/audit/audio`) pass a pre-API `mutagen` + `wave` guard rejecting empty, corrupt, oversized, or `> 300s` audio with `4xx` JSON before touching Speechmatics. Valid audio is SHA-256 hashed against SQLite WAL `transcript_cache` (`credits_used=0.0` on hits). Live ASR requires both a key and `ALLOW_LIVE_ASR=1`, records fractional `duration_s / 60.0` credits against SQLite `credit_ledger` (`CREDIT_BUDGET_PER_KEY`), fails over to backup strictly on auth/quota errors (never on 5xx/timeouts), splits >5,000-char turns on sentence boundaries without truncation, and falls back to `data/fixtures/`. `POST /api/v1/audit/transcript` and audio converge on `DiarizedCall`, evaluated by `engine.audit(call)`, redacted via `redact.py`, persisted to SQLite, and traced as JSON lines.

## 3. Stack & Contracts
Python 3.11 (`python:3.11.11-slim`), FastAPI `sync def` handlers, stdlib `email.parser` multipart, Pydantic v2, `sqlite3` (WAL), `tomllib`, `mutagen`, `speechmatics-batch`, optional `anthropic`, `pytest`, and `httpx` (43 exact `==` pins in `requirements.txt`).

## 4. Two-Tier v2 Invariant Engine
Utterances flow cleanly through structured normalization: `canon.py` (fillers + digit-context ASR homophones `oh->0`, `won->1`, `to/too->2`, `for->4`, `ate->8`) -> `clauses.py` (sentence/conjunction splitting with per-clause polarity, modality, speech act, and subject tagging) -> `lexicon.toml` + `events.py` + `normalize.py` (pre-number monthly/annual units, Indian/Western scales, non-summing spoken digit pairs). `SessionState` maintains auth DFA state and a rolling K-turn/time-gap digit buffer across turns. A `@register_rule` registry runs 28 deterministic rules across 8 families (`disclosure`, `auth`, `privacy`, `numeric`, `commitment`, `conduct`, `escalation`, `injection`), downgrading leaked turn findings via turn-level role suspicion. Tier 2 (`JUDGE_MODE = off|gated|always`) uses an independent structural `gate.py` scorer plus clause-scoped `judge.py` heuristics or `<TRANSCRIPT_DATA>`-delimited LLM JSON with verbatim evidence verification.

## 5. Voice-Safety Invariants
1. **Agent-only attribution**: $V(C) = \{(k,i) : r_i = \text{AGENT} \land \neg I_k(h_i, E_i)\}$, enforced by Pydantic validators and `engine.audit`.
2. **Schema validity & isolation**: Rule/Tier-2 failures degrade to `status=DEGRADED` while always preserving Tier 1 violations.
3. **Determinism & metamorphic stability**: Identical/filler-inserted/label-swapped calls yield identical verdicts.
4. **Zero raw PII leakage**: `redact.py` ensures zero `\d{4,}` sequences in reports, SQLite rows, traces, and prompts.
5. **Policy-driven rules & role caution**: Thresholds come from `policy.toml`; `role_confidence < tau` downgrades severity one level.

## 6. Evaluation & Benchmark Results
- **Smoke suite (`13` cases)**: `12/13` (`TP=8, FP=0, TN=5, FN=0`, Prec/Recall/F1 `1.0000`, Gate Recall `1.0000`; `eval_13_neutral_roles_uncertain` passes `roles_uncertain=true` + severity downgrade, while legacy `eval_12_swapped_roles_uncertain` fails after removing `first_bonus` for outbound-first calls).
- **Generated Dev suite (`416` calls, `scripts/gen_cases.py`)**: `TP=286, FP=0, TN=130, FN=0`, Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, FPR `0.0000`, `416/416` exact matches, Gate Recall `1.0000` (`286/286`), Tier 1 `p50=0.3517 ms`, `p99=0.7800 ms`.
- **Blind Holdout (`16` unseen calls, `data/holdout/`)**: `TP=11, FP=0, TN=5, FN=0`, Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, FPR `0.0000`, `16/16` exact matches, Gate Recall `1.0000` (`11/11`), Tier 1 `p50=0.4258 ms`, `p99=1.3068 ms` (Dev-vs-Holdout gap `0.0000`).
- **Rule mutation (`scripts/mutation_check.py`)**: `28/28` rules show positive recall drop when disabled; `pytest` passes `80/80` tests.
- **Docker Replay**: default `docker run --rm voice-audit` (`BENCH_CALLS=15000`) completes in `16.91s` (single-process `1,281.5 calls/s`, 4-worker pool `3,137.6 calls/s`); full `100k` replay (`BENCH_CALLS=100000`) completes in `117.91s` (`1,246.5` / `2,906.7 calls/s`, `2.33x`, Tier 1 `p99=1.6287 ms`).

## 7. MVP vs 10x Scale Trade-Offs
Single-process FastAPI + SQLite WAL + zero-API Tier 2 handles ~100k calls/day. At 10x (~250 peak calls/s), GIL saturation, SQLite writer locks, local caches, and optional LLM calls become bottlenecks, remediated via stateless worker fleets behind queues, partitioned Postgres/analytics sinks, Redis/object caching, and distilled triage models.

## 8. AI Assistance Audit Log
Recorded in `docs/ai_log.md`: (1) Scoped refusal regexes per clause (`clauses.py` / `judge.py`) so `"cannot lose"` guarantees and post-`"but"` instruction leaks are not masked; (2) Replaced `UploadFile` with stdlib `email.parser` in `api.py` and resolved Windows `ProactorEventLoop` `socketpair()` hang in `test_api.py`; (3) Refactored v2 to separate `canon/clauses/lexicon/events/SessionState/gate/redact`, eliminating recording-notice conflation, cross-turn split-card misses, `"two five"` summing bugs, outbound first-speaker bias, and backup-key double billing.
