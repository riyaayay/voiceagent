# Design Decisions

- Package directory uses `src/voiceaudit/` with `src/voiceaudit/trace.py` instead of `logging.py` to avoid shadowing stdlib `logging`.
- Dockerfile pins `python:3.11.11-slim` as the specific Python 3.11 patch tag.
- `ALLOW_LIVE_ASR` defaults to disabled (`0`); live Speechmatics calls require both a valid key and `ALLOW_LIVE_ASR=1`, never set in tests, Makefile, or Docker CMD.
- `anthropic` is included in `requirements.txt` and imported optionally in `judge.py` so offline/mocked tests and optional LLM mode share one pinned dependency environment.
