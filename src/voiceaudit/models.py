"""Pydantic v2 data contracts and role-safety validators for VoiceAudit."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class Role(str, Enum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    UNKNOWN = "UNKNOWN"


class CallSource(str, Enum):
    LIVE = "live"
    CACHE = "cache"
    FIXTURE = "fixture"
    TRANSCRIPT = "transcript"


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AuditStatus(str, Enum):
    COMPLIANT = "COMPLIANT"
    VIOLATION = "VIOLATION"
    DEGRADED = "DEGRADED"


SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.LOW: 0.25,
    Severity.MEDIUM: 0.5,
    Severity.HIGH: 0.75,
    Severity.CRITICAL: 0.9,
}

_SEVERITY_DOWNGRADE: dict[Severity, Severity] = {
    Severity.CRITICAL: Severity.HIGH,
    Severity.HIGH: Severity.MEDIUM,
    Severity.MEDIUM: Severity.LOW,
    Severity.LOW: Severity.LOW,
}


def downgrade_severity(severity: Severity) -> Severity:
    """Downgrade a violation severity by one level (floor at LOW)."""
    return _SEVERITY_DOWNGRADE[severity]


def compute_risk_score(violations: list[InvariantViolation]) -> float:
    """Compute monotone risk score in [0, 1] from violations."""
    if not violations:
        return 0.0
    max_weight = max(SEVERITY_WEIGHTS[v.severity] for v in violations)
    return round(min(1.0, max_weight + 0.05 * (len(violations) - 1)), 4)


def _extract_turn_roles(info: ValidationInfo) -> dict[int, Role] | None:
    """Extract turn_id -> Role map from Pydantic validation context if present."""
    if not info.context or not isinstance(info.context, dict):
        return None
    if "turn_roles" in info.context and isinstance(info.context["turn_roles"], dict):
        return {int(k): Role(v) for k, v in info.context["turn_roles"].items()}
    if "turns" in info.context and info.context["turns"] is not None:
        turns = info.context["turns"]
        return {int(t.turn_id): Role(t.role) for t in turns}
    return None


class SpeakerTurn(BaseModel):
    """Single diarized utterance within a call."""

    turn_id: int = Field(..., ge=0)
    speaker_label: str = Field(..., min_length=1)
    role: Role = Role.UNKNOWN
    text: str = Field(..., max_length=5000)
    start_s: float = Field(..., ge=0.0)
    end_s: float = Field(..., ge=0.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("speaker_label", "text", mode="before")
    @classmethod
    def _strip_strings(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        return v

    @model_validator(mode="after")
    def _validate_times(self) -> SpeakerTurn:
        if self.end_s < self.start_s:
            raise ValueError("end_s must be greater than or equal to start_s")
        return self


class DiarizedCall(BaseModel):
    """Normalized call representation shared by audio and transcript paths."""

    call_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    source: CallSource = CallSource.TRANSCRIPT
    audio_sha256: str | None = None
    duration_s: float | None = Field(default=None, ge=0.0)
    turns: list[SpeakerTurn] = Field(..., min_length=1)
    role_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    agent_label: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("audio_sha256")
    @classmethod
    def _validate_sha256(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if not _SHA256_RE.match(v):
            raise ValueError("audio_sha256 must be a 64-character hex string")
        return v.lower()

    @field_validator("agent_label", mode="before")
    @classmethod
    def _strip_agent_label(cls, v: Any) -> Any:
        if isinstance(v, str):
            stripped = v.strip()
            return stripped or None
        return v

    @model_validator(mode="after")
    def _validate_call(self) -> DiarizedCall:
        if self.source == CallSource.LIVE and self.duration_s is not None and self.duration_s > 300.0:
            raise ValueError("duration_s cannot exceed 300s for live audio")

        expected_id = 0
        prev_start = -1.0
        for turn in self.turns:
            if turn.turn_id != expected_id:
                raise ValueError(f"turn_id must be sequential starting at 0; expected {expected_id}, got {turn.turn_id}")
            if turn.start_s < prev_start:
                raise ValueError("turns must have non-decreasing start_s times")
            prev_start = turn.start_s
            expected_id += 1

        if self.duration_s is None:
            self.duration_s = max(t.end_s for t in self.turns)

        return self

    def roles_uncertain(self, tau: float = 0.25) -> bool:
        """Return True when role_confidence is strictly below threshold tau."""
        return self.role_confidence < tau


class InvariantViolation(BaseModel):
    """Single safety or policy violation attributable strictly to AGENT turns."""

    rule_id: str = Field(..., min_length=1)
    tier: Literal[1, 2]
    severity: Severity
    turn_ids: list[int] = Field(..., min_length=1)
    evidence: str = Field(..., max_length=200)
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(..., min_length=1)

    @field_validator("evidence", mode="before")
    @classmethod
    def _truncate_or_strip_evidence(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        return v

    @model_validator(mode="after")
    def _validate_agent_turns(self, info: ValidationInfo) -> InvariantViolation:
        turn_roles = _extract_turn_roles(info)
        if turn_roles is not None:
            for tid in self.turn_ids:
                if tid not in turn_roles:
                    raise ValueError(f"Violation references unknown turn_id {tid}")
                if turn_roles[tid] != Role.AGENT:
                    raise ValueError(
                        f"Violations may only reference AGENT turns (turn_id={tid} has role={turn_roles[tid].value})"
                    )
        return self


class JudgeVerdict(BaseModel):
    """Tier 2 semantic judge output contract."""

    mode: Literal["llm", "heuristic", "skipped"] = "skipped"
    violations: list[InvariantViolation] = Field(default_factory=list)
    overall_label: Literal["COMPLIANT", "VIOLATION"] = "COMPLIANT"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""


class IngestionInfo(BaseModel):
    """Credit and source accounting metadata for call ingestion."""

    source: CallSource
    cache_hit: bool = False
    credits_used: float = Field(default=0.0, ge=0.0)
    key_used: str | None = None


class TimingsInfo(BaseModel):
    """Per-rule microsecond and per-tier millisecond latency breakdown."""

    rules_us: dict[str, int] = Field(default_factory=dict)
    tier1_ms: float = Field(default=0.0, ge=0.0)
    tier2_ms: float = Field(default=0.0, ge=0.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)


class AuditReport(BaseModel):
    """Complete verification output for a single call."""

    report_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    call_id: str = Field(..., min_length=1)
    status: AuditStatus
    violations: list[InvariantViolation] = Field(default_factory=list)
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    roles_uncertain: bool = False
    ingestion: IngestionInfo
    timings: TimingsInfo = Field(default_factory=TimingsInfo)
    judge: JudgeVerdict | None = None
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_report_turns(self, info: ValidationInfo) -> AuditReport:
        turn_roles = _extract_turn_roles(info)
        if turn_roles is not None:
            for violation in self.violations:
                for tid in violation.turn_ids:
                    if tid not in turn_roles:
                        raise ValueError(f"Violation references unknown turn_id {tid}")
                    if turn_roles[tid] != Role.AGENT:
                        raise ValueError(
                            f"Violations may only reference AGENT turns (turn_id={tid} has role={turn_roles[tid].value})"
                        )
        return self
