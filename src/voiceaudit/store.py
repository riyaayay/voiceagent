"""SQLite WAL-mode store with one connection per call (transcript_cache & reports)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voiceaudit.models import AuditReport
from voiceaudit.redact import redact_evidence, redact_text


class AuditStore:
    """Thread-safe SQLite store opening one WAL-mode connection per method call."""

    def __init__(self, db_path: str | Path = "voiceaudit.db") -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS transcript_cache (
                        audio_sha256 TEXT PRIMARY KEY,
                        diarized_json TEXT NOT NULL,
                        source TEXT NOT NULL,
                        duration_s REAL NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS reports (
                        report_id TEXT PRIMARY KEY,
                        call_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        risk_score REAL NOT NULL,
                        report_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS credit_ledger (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        key_label TEXT NOT NULL,
                        audio_sha256 TEXT NOT NULL,
                        credits_used REAL NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def get_cached_transcript(self, audio_sha256: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT diarized_json, source, duration_s FROM transcript_cache WHERE audio_sha256 = ?",
                (audio_sha256.lower(),),
            ).fetchone()
            if row is None:
                return None
            return {
                "diarized_json": json.loads(row["diarized_json"]),
                "source": row["source"],
                "duration_s": float(row["duration_s"]),
            }
        finally:
            conn.close()

    def save_cached_transcript(
        self,
        audio_sha256: str,
        diarized_json: dict[str, Any],
        source: str,
        duration_s: float,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(diarized_json, separators=(",", ":"))
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO transcript_cache (audio_sha256, diarized_json, source, duration_s, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (audio_sha256.lower(), payload, source, float(duration_s), now),
                )
        finally:
            conn.close()

    def get_ledger_total(self, key_label: str) -> float:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(credits_used), 0.0) AS total FROM credit_ledger WHERE key_label = ?",
                (key_label,),
            ).fetchone()
            return float(row["total"]) if row is not None else 0.0
        finally:
            conn.close()

    def record_credit_usage(self, key_label: str, audio_sha256: str, credits_used: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO credit_ledger (key_label, audio_sha256, credits_used, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (key_label, audio_sha256.lower(), float(credits_used), now),
                )
        finally:
            conn.close()

    def save_report(self, report: AuditReport) -> None:
        now = datetime.now(timezone.utc).isoformat()
        sanitized_violations = [
            v.model_copy(
                update={
                    "evidence": redact_evidence(v.evidence),
                    "explanation": redact_text(v.explanation),
                }
            )
            for v in report.violations
        ]
        safe_report = report.model_copy(update={"violations": sanitized_violations})
        payload = safe_report.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO reports (report_id, call_id, status, risk_score, report_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        safe_report.report_id,
                        safe_report.call_id,
                        safe_report.status.value,
                        float(safe_report.risk_score),
                        payload,
                        now,
                    ),
                )
        finally:
            conn.close()

    def get_report(self, report_id: str) -> AuditReport | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT report_json FROM reports WHERE report_id = ?",
                (report_id,),
            ).fetchone()
            if row is None:
                return None
            return AuditReport.model_validate_json(row["report_json"])
        finally:
            conn.close()
