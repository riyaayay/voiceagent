"""JSON-line per-call trace logger (named trace.py to avoid shadowing stdlib logging)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voiceaudit.models import AuditReport

_TRACE_LOCK = threading.Lock()


def build_trace_record(report: AuditReport) -> dict[str, Any]:
    """Build a structured JSON-line trace dict for a single audited call."""
    tier1_hit = any(v.tier == 1 for v in report.violations)
    judge_mode = report.judge.mode if report.judge is not None else "skipped"
    tier2_hit = bool(report.judge is not None and judge_mode != "skipped" and report.judge.overall_label == "VIOLATION")
    disagreement = bool(judge_mode != "skipped" and tier1_hit != tier2_hit)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "report_id": report.report_id,
        "call_id": report.call_id,
        "status": report.status.value,
        "risk_score": report.risk_score,
        "roles_uncertain": report.roles_uncertain,
        "violation_count": len(report.violations),
        "ingestion_source": report.ingestion.source.value,
        "cache_hit": report.ingestion.cache_hit,
        "credits_used": report.ingestion.credits_used,
        "rules_us": dict(report.timings.rules_us),
        "tier1_ms": report.timings.tier1_ms,
        "tier2_ms": report.timings.tier2_ms,
        "judge_mode": judge_mode,
        "tier1_vs_tier2_disagreement": disagreement,
        "total_latency_ms": report.timings.total_latency_ms,
        "warnings": list(report.warnings),
    }


def write_trace_line(report: AuditReport, trace_path: str | Path) -> dict[str, Any]:
    """Append one JSON-line trace record to trace_path and return the record."""
    record = build_trace_record(report)
    path = Path(trace_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, separators=(",", ":"))
    with _TRACE_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return record
