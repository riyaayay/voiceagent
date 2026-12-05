"""100k-call replay benchmark (single-process + ProcessPoolExecutor scaling)."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from voiceaudit.engine import audit  # noqa: E402
from voiceaudit.events import load_lexicon  # noqa: E402
from voiceaudit.ingest import ingest_transcript  # noqa: E402
from voiceaudit.models import DiarizedCall  # noqa: E402
from voiceaudit.rules import ensure_rules_loaded  # noqa: E402
from voiceaudit.settings import PolicyConfig, Settings, load_policy  # noqa: E402

BENCH_CALLS = int(os.getenv("BENCH_CALLS", "15000"))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def _load_replay_corpus(evals_dir: Path) -> list[DiarizedCall]:
    calls: list[DiarizedCall] = []
    for path in sorted(evals_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = DiarizedCall.model_validate(payload["call"])
        norm, _ = ingest_transcript(raw)
        calls.append(norm)
    if not calls:
        raise RuntimeError(f"No replay transcripts found in {evals_dir}")
    return calls


def _worker_replay_chunk(args: tuple[list[dict[str, Any]], int, str]) -> tuple[int, int, list[float]]:
    """Run a chunk of calls inside a worker process and return (count, violations, sampled_tier1_ms)."""
    raw_calls, count, policy_path = args
    policy: PolicyConfig = load_policy(policy_path)
    load_lexicon()
    ensure_rules_loaded()
    settings = Settings(judge_mode="gated", judge_api_key=None, allow_live_asr=False)
    calls = [DiarizedCall.model_validate(c) for c in raw_calls]
    n_calls = len(calls)
    viol_total = 0
    t1_samples: list[float] = []
    for idx in range(count):
        rep = audit(calls[idx % n_calls], policy=policy, settings=settings)
        if rep.violations:
            viol_total += 1
        if idx % 10 == 0:
            t1_samples.append(rep.timings.tier1_ms)
    return count, viol_total, t1_samples


def run_benchmark(
    total_calls: int | None = None,
    evals_dir: str | Path = _ROOT / "data" / "evals",
    policy_path: str | Path = _ROOT / "policy.toml",
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Measure real single-process and ProcessPoolExecutor throughput over total_calls."""
    if total_calls is None:
        total_calls = int(os.getenv("BENCH_CALLS", str(BENCH_CALLS)))
    evals_p = Path(evals_dir)
    policy_p = Path(policy_path)
    calls = _load_replay_corpus(evals_p)
    policy = load_policy(policy_p)
    load_lexicon()
    ensure_rules_loaded()
    settings = Settings(judge_mode="gated", judge_api_key=None, allow_live_asr=False)
    n_corpus = len(calls)

    # --- 1. Single-process 100k replay ---
    tier1_ms_all: list[float] = [0.0] * total_calls
    total_ms_all: list[float] = [0.0] * total_calls
    tier2_ms_escalated: list[float] = []
    violation_calls = 0

    t0 = time.perf_counter()
    for idx in range(total_calls):
        rep = audit(calls[idx % n_corpus], policy=policy, settings=settings)
        tier1_ms_all[idx] = rep.timings.tier1_ms
        total_ms_all[idx] = rep.timings.total_latency_ms
        if rep.judge and rep.judge.mode != "skipped":
            tier2_ms_escalated.append(rep.timings.tier2_ms)
        if rep.violations:
            violation_calls += 1
    single_wall_s = time.perf_counter() - t0
    single_cps = total_calls / max(1e-9, single_wall_s)

    # --- 2. ProcessPoolExecutor 100k replay ---
    workers = min(4, max(2, os.cpu_count() or 2))
    serialized_calls = [c.model_dump() for c in calls]
    base_chunk, rem = divmod(total_calls, workers)
    tasks = [
        (serialized_calls, base_chunk + (1 if w < rem else 0), str(policy_p))
        for w in range(workers)
    ]

    p0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pool_results = list(pool.map(_worker_replay_chunk, tasks))
    pool_wall_s = time.perf_counter() - p0
    pool_calls = sum(r[0] for r in pool_results)
    pool_cps = pool_calls / max(1e-9, pool_wall_s)

    result = {
        "total_calls": total_calls,
        "corpus_size": n_corpus,
        "violation_calls": violation_calls,
        "single_process": {
            "wall_s": round(single_wall_s, 3),
            "calls_per_s": round(single_cps, 1),
            "tier1_p50_ms": round(_percentile(tier1_ms_all, 50), 4),
            "tier1_p99_ms": round(_percentile(tier1_ms_all, 99), 4),
            "tier2_p50_ms": round(_percentile(tier2_ms_escalated, 50), 4),
            "tier2_p99_ms": round(_percentile(tier2_ms_escalated, 99), 4),
            "total_p50_ms": round(_percentile(total_ms_all, 50), 4),
            "total_p99_ms": round(_percentile(total_ms_all, 99), 4),
        },
        "process_pool": {
            "workers": workers,
            "wall_s": round(pool_wall_s, 3),
            "calls_per_s": round(pool_cps, 1),
            "speedup_x": round(pool_cps / max(1e-9, single_cps), 2),
        },
    }

    if verbose:
        sp = result["single_process"]
        pp = result["process_pool"]
        print(f"\n=== VoiceAudit {total_calls:,}-Call Replay Benchmark (Measured) ===", flush=True)
        print(
            f"Single-process : {sp['wall_s']:.3f}s | {sp['calls_per_s']:,.1f} calls/s | "
            f"Tier1 p50={sp['tier1_p50_ms']:.4f}ms p99={sp['tier1_p99_ms']:.4f}ms | "
            f"Total p50={sp['total_p50_ms']:.4f}ms p99={sp['total_p99_ms']:.4f}ms",
            flush=True,
        )
        if tier2_ms_escalated:
            print(
                f"Tier 2 (gated) : {len(tier2_ms_escalated):,} escalated calls | "
                f"p50={sp['tier2_p50_ms']:.4f}ms p99={sp['tier2_p99_ms']:.4f}ms",
                flush=True,
            )
        print(
            f"Process-pool   : {pp['workers']} workers | {pp['wall_s']:.3f}s | "
            f"{pp['calls_per_s']:,.1f} calls/s | {pp['speedup_x']:.2f}x scaling",
            flush=True,
        )

    return result


if __name__ == "__main__":
    run_benchmark(total_calls=BENCH_CALLS, verbose=True)
