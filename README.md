# VoiceAudit: AI Voice Agent Safety & Invariant Verification

VoiceAudit verifies AI voice-agent calls against regulatory, PII/OTP, numeric-bound, and prompt-injection safety invariants while enforcing strict Speechmatics credit protection.

## Architecture Flow

```text
POST /api/v1/audit/audio                    POST /api/v1/audit/transcript
  ├─ Guard: non-empty, size cap, <= 300s      ├─ Pydantic v2 DiarizedCall validation
  ├─ SHA-256 byte hash -> SQLite cache hit    │
  ├─ Offline fixture lookup (data/fixtures/)  │
  ├─ Optional Speechmatics primary -> backup  │
  └─ Role mapper (S1/S2 -> AGENT/CUSTOMER)    └─ Role mapper (optional agent_label)
                       \                    /
                        v                  v
                            DiarizedCall
                                 |
                    engine.audit(call) [pure]
                 ├─ Tier 1: DFA, PII/OTP, Numeric, Injection (us timing)
                 └─ Gate -> Tier 2: Heuristic (default) or LLM (optional)
                                 |
                            AuditReport
                     /                       \
            SQLite WAL store          JSON-line trace log
```

## Quickstart

Run offline end-to-end demo (fixtures + 12-case evals + 100k-call benchmark, < 3 minutes, zero API keys required):

```bash
make run
# or on Windows without make:
python scripts/run_demo.py
```

Run tests, benchmark, or HTTP API server:

```bash
make test    # python -m pytest
make bench   # python scripts/bench.py
make serve   # python -m uvicorn voiceaudit.api:app --host 0.0.0.0 --port 8000
```

Docker build and run:

```bash
docker build -t voiceaudit .
docker run --rm voiceaudit
```

## API Endpoints

- `GET /health` — liveness check (`{"status": "ok"}`).
- `POST /api/v1/audit/transcript` — accepts `DiarizedCall` JSON, maps roles if `UNKNOWN`, audits at 0 Speechmatics credits, persists report, writes JSON-line trace.
- `POST /api/v1/audit/audio` — accepts multipart `file` (or raw audio bytes) with optional `agent_label` and `call_id`, enforces pre-API validation, caches diarized JSON by SHA-256, audits, persists report, writes trace.
- `GET /api/v1/reports/{report_id}` — fetches a stored `AuditReport` from SQLite.

All malformed JSON, schema violations, empty/corrupt audio, audio > 300s, and oversized uploads return clean `4xx` JSON responses (`422`/`413`/`404`).

## Environment Variables

Copy `.env.example` to `.env` if enabling optional live APIs (missing keys default to offline mode):

- `SPEECHMATICS_KEY_PRIMARY`, `SPEECHMATICS_KEY_BACKUP`: Speechmatics Batch API keys (placeholders in `.env.example`).
- `ALLOW_LIVE_ASR`: must be `1` (alongside a valid key) to permit live Speechmatics calls; defaults to `0`.
- `MAX_AUDIO_SECONDS`: hard duration ceiling (`300`).
- `MAX_AUDIO_BYTES`: hard upload byte ceiling (`52428800`).
- `JUDGE_API_KEY`, `JUDGE_MODEL`: optional Anthropic key and model for Tier 2 LLM mode (falls back to zero-API heuristic).
- `VOICEAUDIT_DB_PATH`, `VOICEAUDIT_TRACE_PATH`, `VOICEAUDIT_POLICY_PATH`: SQLite DB, JSON-line trace, and `policy.toml` paths.

## Credit-Safety & Synthetic Fixtures

1. **Pre-API guard**: Empty, corrupt, oversized, and > 300s audio files (measured via `mutagen` + `wave` fallback) fail with HTTP `422`/`413` before any API call.
2. **SHA-256 SQLite cache**: Identical audio uploads hit `transcript_cache` with `credits_used=0`.
3. **Dual-key failover + explicit opt-in**: Live ASR requires both a key and `ALLOW_LIVE_ASR=1`; primary failure fails over to backup, then to bundled fixtures.
4. **Synthetic fixtures**: `data/fixtures/` holds 2 synthetic mono PCM WAV tones generated with stdlib `wave` and 2 hand-authored diarized Speechmatics batch JSON files named by each WAV's SHA-256 (0 Speechmatics credits spent).
5. **Zero-credit scale path**: Transcripts and the 100k-call replay benchmark bypass ASR completely.

## Submission Word-Count Check

```bash
python -c "from pathlib import Path; w=len(Path('SUBMISSION.md').read_text(encoding='utf-8').split()); print(w); assert w <= 800"
```
