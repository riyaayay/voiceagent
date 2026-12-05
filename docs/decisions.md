# Design Decisions

- Package directory uses `src/voiceaudit/` with `src/voiceaudit/trace.py` instead of `logging.py` to avoid shadowing stdlib `logging`.
- Dockerfile pins `python:3.11.11-slim` as the specific Python 3.11 patch tag.
- `ALLOW_LIVE_ASR` defaults to disabled (`0`); live Speechmatics calls require both a valid key and `ALLOW_LIVE_ASR=1`, never set in tests, Makefile, or Docker CMD.
- `anthropic` is included in `requirements.txt` and imported optionally in `judge.py` so offline/mocked tests and optional LLM mode share one pinned dependency environment.
- Verified `speechmatics-batch==1.2.0` exposes synchronous `speechmatics.batch.Client(api_key=...)` alongside `AsyncClient`, using `TranscriptionConfig(language="en", diarization="speaker")` and `client.transcribe(..., format_type=FormatType.JSON, wait=60)` returning `Transcript` with word/punctuation `results` and `alternatives[0].speaker`.
- Role mapper confidence uses normalized score margin `(s1 - s2) / (abs(s1) + abs(s2) + 0.50)` with a small `0.10` first-speaker tie-breaker so clear role asymmetry exceeds `tau=0.25` while ambiguous or swapped calls fall below `tau`.
- Audio upload endpoint parses `multipart/form-data` using stdlib `email.parser.BytesParser` (via an async body-streaming `Depends` feeding `sync def` handlers) to stay strictly within the fixed dependency stack without adding `python-multipart`.
- v2 central PII redaction (`redact.py`) masks all 4+ digit runs keeping at most 2 leading/trailing digits (`41************11`) so `re.search(r"\d{4,}", ...)` is guaranteed empty across all reports, DB rows, traces, and LLM prompts.
- v2 role mapper (`roles.py`) removes `first_bonus` and treats 1–2 word greetings/openers (`"Hello?"`, `"Okay."`) as neutral so outbound customer-first calls are not mislabeled as agent.



