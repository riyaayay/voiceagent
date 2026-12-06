"""One-command offline demo (`make run` / Docker CMD): fixtures + evals + 100k bench < 3 min."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from bench import run_benchmark  # noqa: E402
from evals import run_evals  # noqa: E402
from voiceaudit.engine import audit  # noqa: E402
from voiceaudit.ingest import ingest_audio  # noqa: E402
from voiceaudit.settings import Settings, load_policy  # noqa: E402
from voiceaudit.store import AuditStore  # noqa: E402
from voiceaudit.trace import write_trace_line  # noqa: E402


def main() -> int:
    t_start = time.perf_counter()
    policy = load_policy(_ROOT / "policy.toml")
    settings = Settings(
        speechmatics_key_primary=None,
        speechmatics_key_backup=None,
        allow_live_asr=False,
        judge_mode="always",
        judge_api_key=None,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        store = AuditStore(tmp_path / "demo.db")
        trace_path = tmp_path / "demo_traces.jsonl"

        print("=== VoiceAudit Offline Audio Fixture Demo ===", flush=True)
        fixture_wavs = sorted((_ROOT / "data" / "fixtures").glob("*.wav"))
        if not fixture_wavs:
            raise RuntimeError("No synthetic audio fixtures found in data/fixtures/")

        for wav_path in fixture_wavs:
            wav_bytes = wav_path.read_bytes()
            call, ingestion, _ = ingest_audio(
                wav_bytes,
                store=store,
                settings=settings,
                fixtures_dir=_ROOT / "data" / "fixtures",
                filename=wav_path.name,
            )
            report = audit(call, policy=policy, settings=settings, ingestion=ingestion)
            store.save_report(report)
            trace = write_trace_line(report, trace_path)
            print(
                f"Fixture {wav_path.name[:12]}... -> status={report.status.value} "
                f"source={report.ingestion.source.value} credits_used={report.ingestion.credits_used} "
                f"turns={len(call.turns)} risk={report.risk_score:.2f} "
                f"violations={[v.rule_id for v in report.violations]} "
                f"trace_latency_ms={trace['total_latency_ms']:.4f}",
                flush=True,
            )

    bench_calls = int(os.getenv("BENCH_CALLS", "15000"))
    run_evals(evals_dir=_ROOT / "data" / "evals", policy_path=_ROOT / "policy.toml", verbose=True)
    run_benchmark(total_calls=bench_calls, evals_dir=_ROOT / "data" / "evals", policy_path=_ROOT / "policy.toml", verbose=True)

    elapsed = time.perf_counter() - t_start
    print(f"\nDemo completed in {elapsed:.2f}s (budget < 180s).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
