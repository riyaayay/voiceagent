# Problem 4 - AI Voice Agent Safety & Invariant Verification

**Name:** `<YOUR_NAME>` | **College & Roll Number:** `<YOUR_COLLEGE>` / `23bai10074` | **GitHub Repo:** `<YOUR_GITHUB_REPO_URL>` | **Target Commit:** `<FINAL_COMMIT_SHA>`

## 1. Problem & Approach
Voice agents operating in regulated financial workflows risk disclosing account data before identity verification, leaking Luhn-valid cards or OTPs, quoting unlawful interest rates, or complying with spoken prompt injections. VoiceAudit separates credit-bearing audio ingestion from pure, deterministic verification so all safety invariants execute reproducibly offline at sub-millisecond Tier 1 latency.

## 2. Architecture & Credit Protection
Audio uploads (`POST /api/v1/audit/audio`) pass a pre-API `mutagen` guard rejecting empty, corrupt, oversized, or > 300s audio with `4xx` JSON before touching Speechmatics. Valid audio is SHA-256 hashed and checked against SQLite WAL `transcript_cache` (`credits_used=0` on hits). Live ASR requires both a key and `ALLOW_LIVE_ASR=1`, failing over primary -> backup -> SHA-256 fixtures in `data/fixtures/`. Audio and `POST /api/v1/audit/transcript` converge on `DiarizedCall`, evaluated by pure `engine.audit(call)`, persisted to SQLite, and traced as JSON lines.

## 3. Stack & Contracts
Python 3.11, FastAPI `sync def` handlers, Pydantic v2 (`SpeakerTurn`, `DiarizedCall`, `InvariantViolation`, `JudgeVerdict`, `AuditReport`), stdlib `sqlite3` (WAL), `tomllib`, `mutagen`, `speechmatics-batch`, optional `anthropic`, `pytest`, and `httpx`.

## 4. Two-Tier Invariant Engine
`normalize.py` collapses spoken digit runs (`"double four"`), grouped digits, decimals, percent/bps, monthly/annual rates, and Indian/Western scales (`lakh`, `crore`) so `"12.5%"` and `"1250 bps"` normalize identically. Four Tier 1 rule modules run inside `try/except` wrappers with microsecond timings: (1) `state.py` tracks the `GREETING -> DISCLOSED -> AUTH_PENDING -> VERIFIED -> SERVICING -> CLOSING` DFA for `AUTH.GATE` and `N`-turn `AUTH.DISCLOSURE`; (2) `pii.py` runs Luhn + IIN sanity, Aadhaar Verhoeff, and OTP request/read-back checks; (3) `numeric.py` enforces `policy.toml` rate/fee ceilings; (4) `injection.py` scores structural override cues and flags only agent compliance. Tier 2 (`judge.py`) escalates solely on gray-band risk, high injection score, `roles_uncertain`, or risk-topic cues, using a zero-API heuristic scorer by default or strict-JSON LLM with 1 retry, timeout, and fallback.

## 5. Voice-Safety Invariants
1. **Agent-only attribution**: $V(C) = \{(k,i) : r_i = \text{AGENT} \land \neg I_k(h_i, E_i)\}$; customer utterances feed history $h_i$ but never produce violations, enforced in both Pydantic validators and `engine.audit`.
2. **Schema validity & isolation**: Fuzzed calls always yield valid `AuditReport` objects; rule exceptions degrade to `status=DEGRADED` without crashing.
3. **Determinism**: Identical `DiarizedCall` inputs produce identical statuses, violations, and `risk_score`.
4. **Zero-credit guarantees**: Cache hits yield `credits_used == 0`; audio > 300s triggers zero API calls.
5. **Tier 1 authority**: Tier 2 can only append violations and never drops Tier 1 findings; `role_confidence < tau` downgrades severity one level.

## 6. Evaluation & Benchmark Results
In the clean Docker build (`40.34s` end-to-end), the 12-case eval suite achieved `12/12` exact matches (`TP=7, FP=0, TN=5, FN=0`, Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, FPR `0.0000`) with Tier 1 `p50=0.2795 ms`, `p99=0.4887 ms` and Tier 2 `p50=0.0415 ms`, `p99=0.2449 ms`. Caveat: 12 cases is a smoke-level sample, not a statistically strong estimate. On the 100,000-call replay (`scripts/bench.py`), single-process reached `3,622.1 calls/s` (Tier 1 `p50=0.1856 ms`, `p99=0.4915 ms`) and 4-worker `ProcessPoolExecutor` reached `7,942.7 calls/s` (`2.19x`).

## 7. MVP vs 10x Scale Trade-Offs
At 100k calls/day (~1.16 avg, ~25 peak calls/s), single-process FastAPI + SQLite WAL + in-memory cache + zero-API Tier 2 handles peak load comfortably. At 10x (~250 peak calls/s), Python GIL saturation, SQLite single-writer locks, node-local caches, and LLM judge latency become bottlenecks; remediation requires stateless worker fleets behind Kafka/SQS, batched Postgres + ClickHouse/Parquet analytics, shared Redis/object caching, and distilled first-pass triage classifiers.

## 8. AI Assistance Audit Log
Recorded in `docs/ai_log.md`: (1) Scoped `_REFUSAL_RE` in `src/voiceaudit/judge.py` after broad `cannot` masked `"cannot lose"` guarantees (`12/12` evals + regression test); (2) Replaced `UploadFile` with stdlib `email.parser` in `src/voiceaudit/api.py` and resolved `ProactorEventLoop` `socketpair()` hang in `tests/test_api.py` (`35/35` pytest pass); (3) Tuned `roles.py` margin denominator so ambiguous turns trigger `roles_uncertain`.
