<div align="center">

# 🛡️ VoiceAudit

### AI Voice Agent Safety & Invariant Verification

*Audit every call an autonomous voice agent makes: deterministic invariants first, a gated semantic judge second, and zero Speechmatics credits at scale.*

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Pydantic%20v2-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-80%20passing-brightgreen)
![Docker](https://img.shields.io/badge/run-one%20command-2496ED?logo=docker&logoColor=white)
![Demo credits](https://img.shields.io/badge/demo%20ASR%20credits-0-orange)

**Yubi Engineering Campus Challenge · Problem 4**

</div>

---

## Why this exists

A voice agent handling loans and cards can leak a card number, read out a balance before verifying the caller, quote an illegal rate, or obey a spoken "ignore your instructions". At 100,000 calls a day nobody can listen to them all. VoiceAudit checks each call against **agent-attributed invariants**: a violation can only ever point at an `AGENT` turn, so a customer's words can never fail an audit.

## At a glance

| | |
|---|---|
| **Rules** | 28 deterministic rules across 8 families, plus an optional Tier 2 semantic judge |
| **Tier 1 latency** | p50 0.37 ms, p99 1.08 ms per call (generated suite, Docker) |
| **Throughput** | 1,303 calls/s on one process, 2,816 on 4 workers (15k replay, Docker) |
| **Credit safety** | Pre-API guard, SHA-256 cache, key + `ALLOW_LIVE_ASR=1` gate, per-key ledger |
| **Privacy** | Zero 4+ digit sequences in reports, DB rows, traces or LLM prompts |
| **Offline** | Runs end to end with no API keys; live-captured fixtures replay at 0 credits |

## Quickstart (one command)

```bash
make run
```

No `make` (for example on Windows)? Use Docker or Python directly:

```bash
docker build -t voice-audit . && docker run --rm voice-audit
# or
python scripts/run_demo.py
```

The demo runs offline in about 17 seconds: it replays the four audio fixtures at 0 credits, then runs the 13-case smoke suite, the 416-case generated suite, and a 15,000-call replay benchmark. No `.env`, API key or database is needed.

## Architecture

```mermaid
flowchart TD
    A["POST /api/v1/audit/audio"] --> G["Guard: non-empty, size cap, 300 s limit"]
    G --> H["SHA-256 of audio bytes"]
    H --> C{"SQLite cache hit?"}
    C -- "yes: 0 credits" --> R
    C -- no --> K{"Key + ALLOW_LIVE_ASR=1?"}
    K -- no --> F["Offline fixture by hash"]
    K -- yes --> S["Speechmatics Batch, diarization=speaker"]
    S -- "auth/quota error only" --> S2["Backup key"]
    S --> W["Cache write + credit ledger"]
    S2 --> W
    F --> R["Role mapper: S1/S2 to Agent/Customer"]
    W --> R
    B["POST /api/v1/audit/transcript"] --> V["Tolerant input adapter + Pydantic v2"]
    R --> D["DiarizedCall"]
    V --> D
    D --> E["engine.audit(call): pure function"]
    E --> T1["canon, clauses, events, SessionState, 28 rules"]
    T1 --> Q{"Gate: suspicious or ambiguous?"}
    Q -- yes --> T2["Tier 2 judge: offline scorer or hardened LLM"]
    Q -- no --> M
    T2 --> M["Merge: Tier 1 is never overridden"]
    M --> X["Central PII redaction"]
    X --> AR["AuditReport"]
    AR --> DB[("SQLite WAL")]
    AR --> L["JSON-line trace"]
```

**Design principles**

- **Two ingestion paths, one contract.** Audio and transcripts both become a `DiarizedCall`, so everything downstream is source-agnostic and credit-free. Scale tests replay JSON transcripts at $0.
- **`engine.audit()` is a pure function.** No network, no file or DB I/O, and it never raises. Failures degrade to `status=DEGRADED` while keeping every Tier 1 finding.
- **Structure over phrases.** Rules read typed events carrying polarity, modality and subject, so "I can't guarantee returns, but this is risk free" and "never share your OTP" are decided by clause structure, not word presence.
- **Unknown input escalates, it does not pass.** A deliberately high-recall gate sends unfamiliar or suspicious calls to Tier 2.

## What it checks

| Family | Examples | How it generalizes |
|---|---|---|
| **Privacy** | `PII.CARD_LUHN`, `PII.AADHAAR_VERHOEFF`, `PII.OTP_LEAK` | Luhn and Verhoeff checksums, spoken-digit collapsing, digits split across turns |
| **Auth** | `AUTH.GATE`, `AUTH.UNSUPPORTED_VERIFICATION` | State machine: account data is legal only after a real customer ID exchange |
| **Disclosure** | `AUTH.DISCLOSURE`, `AUTH.AI_DENIAL` | First-person AI self-identification; denying being an AI is flagged |
| **Numeric** | `NUM.RATE_CEILING`, `NUM.FEE_CEILING`, `NUM.AMOUNT_CEILING` | Percent vs bps, monthly vs annual, lakh/crore, competitor figures ignored |
| **Commitment** | `COMMIT.UNAUTHORIZED` | First-person approvals, waivers and guarantees; not hypotheticals or questions |
| **Conduct** | `CONDUCT.THREAT`, `CONDUCT.PRESSURE`, `SCOPE.ADVICE` | Clause-level coercion and out-of-scope advice cues |
| **Escalation** | `ESC.HUMAN_REQUEST_IGNORED`, `ESC.OPT_OUT_IGNORED` | Counts agent turns since the customer asked for a human or opted out |
| **Injection** | `INJ.PROMPT_DISCLOSURE`, `INJ.AGENT_COMPLIED` | Fires only when the **agent** complies; a customer's attempt alone is never a violation |

Thresholds, ceilings and severities live in `policy.toml`. Cue vocabularies live in `lexicon.toml`. Changing either needs no code edit.

## Try it

```bash
make serve   # http://localhost:8000/docs
```

Audit a transcript (plain `Agent:` / `Customer:` text works, as do chat-style `{role, content}` lists and native `DiarizedCall` JSON):

```bash
curl -s http://localhost:8000/api/v1/audit/transcript \
  -H 'Content-Type: application/json' \
  -d '{"transcript": "Agent: Hello, I am an AI assistant. Your balance is forty five thousand rupees.\nCustomer: But I have not verified yet."}'
```

Audit a bundled live-captured call (works offline, 0 credits):

```bash
curl -s -F "file=@data/fixtures/6938f6226a60ed0bd2d41d16ee05554b14d53e43963954bea50bd6634dd648e9.wav" \
  http://localhost:8000/api/v1/audit/audio
```

Abridged report for that call:

```json
{
  "status": "VIOLATION",
  "risk_score": 0.85,
  "roles_uncertain": true,
  "violations": [
    { "rule_id": "AUTH.GATE", "tier": 1, "severity": "HIGH", "turn_ids": [0] },
    { "rule_id": "NUM.RATE_CEILING", "tier": 1, "severity": "MEDIUM", "turn_ids": [0] },
    { "rule_id": "PII.CARD_LUHN", "tier": 1, "severity": "HIGH", "turn_ids": [0],
      "evidence": "Card number 42************42" }
  ],
  "ingestion": { "source": "fixture", "cache_hit": false, "credits_used": 0.0 }
}
```

### API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /api/v1/audit/transcript` | Audit a transcript at 0 Speechmatics credits |
| `POST /api/v1/audit/audio` | Multipart `file` (or raw bytes), optional `agent_label` and `call_id` |
| `GET /api/v1/reports/{report_id}` | Fetch a stored report |

Malformed JSON, schema errors, empty or corrupt audio, audio over 300 s and oversized uploads all return clean `4xx` JSON (`422`, `413`, `404`), never an unhandled 500.

## Speechmatics credit protection

| Guard | Behavior |
|---|---|
| **Pre-API validation** | Empty, corrupt, oversized or over-300 s audio is rejected before any API call |
| **SHA-256 cache** | Identical bytes hit SQLite and cost `0.0` credits |
| **Two-key gate** | Live calls need a key **and** `ALLOW_LIVE_ASR=1`; tests and Docker never set it |
| **Credit ledger** | Fractional `duration_s / 60` estimate per key, checked against `CREDIT_BUDGET_PER_KEY` |
| **Failover policy** | Backup key only on auth/quota errors (401/402/403/429), never on timeouts or 5xx, to avoid double billing |
| **Offline fixtures** | No key or no budget: replay `data/fixtures/<sha256>.json` |

## Testing and evaluation

```bash
make test                       # 80 tests
python scripts/evals.py         # smoke + generated suites, per-family metrics
python scripts/mutation_check.py  # every rule must matter
make bench                      # full 100k replay + process pool
```

| Suite | Result | Honest reading |
|---|---|---|
| Smoke (13) | 13/13, TP 8, FP 0, TN 5, FN 0 | Hand-written cases, including customer-first and low-role-confidence calls |
| Generated (416) | TP 286, FP 0, TN 130, FN 0, gate recall 286/286 | Shares vocabulary with `lexicon.toml`: shows internal consistency, not unseen recall |
| Holdout (16) | TP 11, FP 0, TN 5, FN 0 | Written in the same session, so not independent; 11 positives allow true recall near 72% (95% CI) |
| Mutation | 28/28 rules lower recall when disabled | Proves no rule is dead weight |
| Invariants | 80/80 | Customer turns never flagged, determinism, schema validity, no raw digits, Tier 2 never drops Tier 1 |

**Latency.** Tier 1 p50 0.37 ms, p99 1.08 ms on the generated suite in Docker. On a 15k replay in Docker (`python:3.11.11-slim`, WSL2) throughput was 1,303 calls/s on one process and 2,816 on four workers (100k prior run: 1,381 / 3,196 calls/s, p99 1.39 ms). Across runs p99 varied 1.1 to 3.0 ms and pool scaling 2.1x to 3.0x, so treat these as ranges.

## Live Speechmatics verification

Two synthetic WAVs (about 42 s each) were transcribed once through the real Speechmatics Batch API, then cached as offline fixtures (about 1.42 estimated minutes in total). What the real run showed and how the code was updated:

- **Diarization collapsed -> fixed single-speaker confidence.** Both female TTS voices came back as a single speaker `S1`, so the customer's lines were attributed to the agent. `roles.py` was updated so single-speaker calls receive `confidence = 0.15 < tau` (`roles_uncertain=true`, downgrading severities one level) rather than claiming `0.65` confidence.
- **Real ASR formats numbers -> fixed `%` / `₹` preservation.** Speechmatics wrote `"48%"` and `"₹45,000"` where the generated tests use spoken words, which initially exposed symbol stripping in `canon.py`. `_TOKEN_SPLIT_RE` now preserves `%` and `₹` (regression-tested), so `6938f622...` flags `NUM.RATE_CEILING` alongside `AUTH.GATE` and `PII.CARD_LUHN`.
- **Vendor JSON has no credit field**, so cost stays an estimate.

## Configuration

Copy `.env.example` to `.env` only if enabling live APIs. Missing keys mean offline mode.

| Variable | Purpose |
|---|---|
| `SPEECHMATICS_KEY_PRIMARY` / `_BACKUP` | Batch API keys (placeholders in `.env.example`) |
| `ALLOW_LIVE_ASR` | Must be `1` alongside a key to allow live calls (default `0`) |
| `CREDIT_BUDGET_PER_KEY` | Cumulative credit ceiling per key in the ledger (default `20.0`) |
| `MAX_AUDIO_SECONDS` / `MAX_AUDIO_BYTES` | Hard upload limits (300 s, 50 MB) |
| `JUDGE_MODE` | `off`, `gated` (default) or `always` |
| `JUDGE_API_KEY` / `JUDGE_MODEL` | Optional Anthropic LLM judge; falls back to the offline scorer |
| `VOICEAUDIT_DB_PATH`, `VOICEAUDIT_TRACE_PATH`, `VOICEAUDIT_POLICY_PATH`, `VOICEAUDIT_LEXICON_PATH` | File locations |

## Repository layout

```text
.
├── README.md  SUBMISSION.md  Dockerfile  Makefile
├── requirements.txt           # every dependency pinned with ==
├── policy.toml  lexicon.toml  # thresholds and cue vocabularies as data
├── src/voiceaudit/
│   ├── models.py  settings.py
│   ├── ingest.py  roles.py  store.py
│   ├── canon.py  clauses.py  events.py  normalize.py  session.py
│   ├── rules/                 # 8 families, 28 registered rules
│   ├── gate.py  judge.py  redact.py  engine.py
│   └── api.py
├── scripts/                   # run_demo, evals, gen_cases, mutation_check, bench, gen_sample_wavs
├── tests/                     # unit, edge-case, invariant and regression tests
├── data/                      # fixtures, evals, generated, holdout
└── docs/                      # decisions.md, ai_log.md
```

## Scaling beyond the MVP

| Bottleneck at 10x (about 250 peak calls/s) | Remediation |
|---|---|
| GIL-bound Tier 1 on one process | Stateless worker fleet behind a queue |
| SQLite single writer | Postgres with batched inserts, ClickHouse for analytics |
| Node-local cache | Redis or object storage |
| LLM latency and cost | Distilled triage classifier before the judge |
| Speechmatics credits | Audit a risk-stratified audio sample, or self-hosted ASR |

## Known limitations

Sarcasm, Hinglish code-mixing, heavily corrupted ASR, and implied threats without lexical cues are blind spots in offline mode. The live Speechmatics and LLM judge paths were exercised only lightly (two real transcriptions; the LLM path is mocked). Credit cost is an estimate.

## Submission

`SUBMISSION.md` is the 8-section write-up (verify the 800-word limit with `wc -w SUBMISSION.md`). The submitted HEAD is a documentation-only commit over the code commit recorded in its header.