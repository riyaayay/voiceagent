# VoiceAudit: AI Voice Agent Safety & Invariant Verification (v2)

VoiceAudit verifies AI voice-agent calls against regulatory, PII/OTP, numeric-bound, commitment, conduct, escalation, and prompt-injection safety invariants while enforcing strict Speechmatics credit protection and zero raw 4+ digit leakage.

## Architecture Flow

```text
POST /api/v1/audit/audio                    POST /api/v1/audit/transcript
  ├─ Guard: non-empty, size cap, <= 300s      ├─ Pydantic v2 DiarizedCall validation
  ├─ SHA-256 byte hash -> SQLite cache hit    │
  ├─ Credit ledger budget & fixture fallback  │
  ├─ Optional Speechmatics primary -> backup  │  (failover only on auth/quota; sentence chunking)
  └─ Role mapper (no first-speaker bias)      └─ Role mapper (optional agent_label)
                       \                    /
                        v                  v
                            DiarizedCall
                                 |
                    engine.audit(call) [pure]
                 ├─ Canon & Clauses: canon.py + clauses.py (polarity, modality, speech_act, subject)
                 ├─ Typed Events: lexicon.toml + events.py + normalize.py
                 ├─ Tier 1 Registry (rules/): 8 families, 28 registered rules over SessionState
                 ├─ Independent Gate (gate.py): unknown_event_density & structural suspicion
                 ├─ Tier 2 Judge (judge.py, JUDGE_MODE=off|gated|always): heuristic / hardened LLM + evidence check
                 └─ Central Redactor (redact.py): zero raw 4+ digit sequences in reports/traces/DB
                                 |
                            AuditReport
                     /                       \
            SQLite WAL store          JSON-line trace log (incl. tier1_vs_tier2_disagreement)
```

## Quickstart

Run the full offline end-to-end demo (fixtures + 13 smoke cases + 416 generated evals + 15k default / 100k full replay benchmark, no API keys required):

```bash
make run
# or directly in Docker (recommended on Windows without make):
docker build -t voice-audit . && docker run --rm voice-audit
# or directly with Python:
python scripts/run_demo.py
```

Run tests, scenario generator, evals (with optional holdout), rule mutation check, benchmark, or HTTP API server:

```bash
make test                                          # python -m pytest
python scripts/gen_cases.py                        # regenerate data/generated/cases.jsonl (seed=42)
python scripts/evals.py                            # 12 smoke cases + 416 generated per-family evals
python scripts/evals.py --holdout path/to/holdout  # compare against blind holdout JSONL/dir
python scripts/mutation_check.py                   # verify all 28 registered rules drop recall when disabled
make bench                                         # python scripts/bench.py (100k single + ProcessPool)
make serve                                         # python -m uvicorn voiceaudit.api:app --host 0.0.0.0 --port 8000
```

Docker build and run:

```bash
docker build -t voice-audit .
docker run --rm voice-audit
docker run --rm voice-audit pytest -v
```

## API Endpoints

- `GET /health` — liveness check (`{"status": "ok"}`).
- `POST /api/v1/audit/transcript` — accepts `DiarizedCall` JSON, maps roles if `UNKNOWN`, audits at 0 Speechmatics credits, persists redacted report, writes JSON-line trace.
- `POST /api/v1/audit/audio` — accepts multipart `file` (or raw audio bytes) with optional `agent_label` and `call_id`, enforces pre-API validation, caches diarized JSON by SHA-256, audits, persists redacted report, writes trace.
- `GET /api/v1/reports/{report_id}` — fetches a stored `AuditReport` from SQLite.

All malformed JSON, schema violations, empty/corrupt audio, audio > 300s, and oversized uploads return clean `4xx` JSON responses (`422`/`413`/`404`).

## Environment Variables

Copy `.env.example` to `.env` if enabling optional live APIs (missing keys default to offline mode):

- `SPEECHMATICS_KEY_PRIMARY`, `SPEECHMATICS_KEY_BACKUP`: Speechmatics Batch API keys (placeholders in `.env.example`).
- `ALLOW_LIVE_ASR`: must be `1` (alongside a valid key) to permit live Speechmatics calls; defaults to `0`.
- `CREDIT_BUDGET_PER_KEY`: maximum cumulative Speechmatics credits allowed per API key in SQLite `credit_ledger` (`100.0` default).
- `MAX_AUDIO_SECONDS`: hard duration ceiling (`300`).
- `MAX_AUDIO_BYTES`: hard upload byte ceiling (`52428800`).
- `JUDGE_MODE`: Tier 2 execution policy (`off`, `gated`, or `always`; defaults to `gated`).
- `JUDGE_API_KEY`, `JUDGE_MODEL`: optional Anthropic key and model for Tier 2 LLM mode (falls back to zero-API heuristic).
- `VOICEAUDIT_DB_PATH`, `VOICEAUDIT_TRACE_PATH`, `VOICEAUDIT_POLICY_PATH`, `VOICEAUDIT_LEXICON_PATH`: SQLite DB, JSON-line trace, `policy.toml`, and `lexicon.toml` paths.

## Credit-Safety & Verification Invariants

1. **Pre-API guard**: Empty, corrupt, oversized, and > 300s audio files (measured via `mutagen` + `wave` fallback) fail with HTTP `422`/`413` before any API call.
2. **SHA-256 cache & credit ledger**: Identical audio uploads hit `transcript_cache` with `credits_used=0.0`; live calls track fractional duration credits (`duration_s / 60.0`) against `CREDIT_BUDGET_PER_KEY` and only fail over to backup on auth/quota errors (never on transient 5xx/timeouts).
3. **Structured v2 pipeline**: Utterances flow `canon.py` -> `clauses.py` -> `events.py` (`lexicon.toml`) -> `SessionState` (`session.py`) -> `@register_rule` registry (`rules/`, 8 families / 28 rules) -> independent `gate.py` -> clause-scoped `judge.py` with verbatim evidence verification -> `redact.py`.
4. **AGENT-only & zero raw 4+ digit invariants**: Enforced by both Pydantic validators and `engine.audit()`; all stored reports, evidence snippets, DB rows, JSON traces, and LLM prompts contain zero 4+ contiguous digits.
5. **Live-captured & synthetic offline fixtures**: `data/fixtures/` includes 2 synthetic WAV tones and 2 Speechmatics Batch diarized WAV/JSON pairs (`6938f622...` violating, `9f67a0b4...` single-speaker capture) replaying offline at `0.0` credits (no API keys required). Regenerate sample WAVs on Windows via `python scripts/gen_sample_wavs.py`.

## Submission Word-Count Check

Submitted HEAD is a documentation-only commit over code commit 5085a76.

```bash
wc -w SUBMISSION.md
```
