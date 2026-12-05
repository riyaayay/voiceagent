"""Pydantic v2 data contracts and role-safety validators for VoiceAudit."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DIALOGUE_LINE_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?([A-Za-z][A-Za-z0-9 _.-]{0,30})\s*:\s*(.*)$")

_ROLE_ALIASES: dict[str, str] = {
    "AGENT": "AGENT",
    "ASSISTANT": "AGENT",
    "BOT": "AGENT",
    "AI": "AGENT",
    "CUSTOMER": "CUSTOMER",
    "USER": "CUSTOMER",
    "CALLER": "CUSTOMER",
    "CLIENT": "CUSTOMER",
    "HUMAN": "CUSTOMER",
    "UNKNOWN": "UNKNOWN",
}


def _normalize_role_value(raw: Any) -> Any:
    if isinstance(raw, Enum):
        return raw
    if isinstance(raw, str):
        mapped = _ROLE_ALIASES.get(raw.strip().upper())
        if mapped is not None:
            return mapped
    return raw


def _infer_role_from_speaker(label: str) -> str:
    norm = re.sub(r"[\s_-]+", " ", label.strip().upper())
    if norm in ("AGENT", "ASSISTANT", "BOT", "AI", "AI AGENT", "AI ASSISTANT"):
        return "AGENT"
    if norm in ("CUSTOMER", "USER", "CALLER", "CLIENT"):
        return "CUSTOMER"
    return "UNKNOWN"


def _parse_plain_dialogue(raw_text: str) -> list[dict[str, Any]]:
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Transcript text cannot be empty")

    turns: list[dict[str, Any]] = []
    cursor_s = 0.0
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _DIALOGUE_LINE_RE.match(line)
        if m and m.group(1).strip().lower() not in ("http", "https"):
            label = m.group(1).strip()
            utterance = m.group(2).strip()
            if not utterance:
                raise ValueError(f"Empty utterance for speaker '{label}'")
            idx = len(turns)
            turns.append(
                {
                    "turn_id": idx,
                    "speaker_label": label,
                    "role": _infer_role_from_speaker(label),
                    "text": utterance,
                    "start_s": cursor_s,
                    "end_s": cursor_s + 1.5,
                }
            )
            cursor_s += 2.0
        elif turns:
            turns[-1]["text"] = f"{turns[-1]['text']} {line}".strip()
        else:
            raise ValueError("Plain-text transcript lines must use '<Speaker>: <text>' format")

    if not turns:
        raise ValueError("Plain-text transcript produced zero speaker turns")
    return turns


def _coerce_turn_item(item: Any, idx: int, cursor_s: float) -> tuple[Any, float]:
    if not isinstance(item, dict):
        return item, cursor_s

    turn = dict(item)
    if "text" not in turn:
        if "content" in turn:
            turn["text"] = turn.pop("content")
        else:
            raise ValueError(f"Turn {idx} must include 'text' or 'content'")

    if isinstance(turn["text"], str) and not turn["text"].strip():
        raise ValueError(f"Turn {idx} text cannot be empty")

    raw_role = turn.get("role")
    if "role" in turn:
        turn["role"] = _normalize_role_value(raw_role)

    if "speaker_label" not in turn:
        if "speaker" in turn and isinstance(turn["speaker"], str):
            turn["speaker_label"] = turn["speaker"]
        elif isinstance(raw_role, str) and raw_role.strip():
            turn["speaker_label"] = raw_role.strip()
        elif isinstance(turn.get("role"), str) and turn["role"] != "UNKNOWN":
            turn["speaker_label"] = turn["role"]
        else:
            turn["speaker_label"] = f"S{(idx % 2) + 1}"

    if "role" not in turn:
        turn["role"] = _infer_role_from_speaker(str(turn["speaker_label"]))

    if "turn_id" not in turn:
        turn["turn_id"] = idx

    if "start_s" not in turn and "end_s" not in turn:
        turn["start_s"] = cursor_s
        turn["end_s"] = cursor_s + 1.5
        next_cursor = cursor_s + 2.0
    elif "start_s" in turn and "end_s" not in turn and isinstance(turn["start_s"], (int, float)):
        turn["end_s"] = float(turn["start_s"]) + 1.5
        next_cursor = float(turn["start_s"]) + 2.0
    elif "end_s" in turn and "start_s" not in turn and isinstance(turn["end_s"], (int, float)):
        turn["start_s"] = max(cursor_s, float(turn["end_s"]) - 1.5)
        next_cursor = max(cursor_s, float(turn["end_s"])) + 0.5
    else:
        try:
            next_cursor = max(cursor_s, float(turn.get("end_s", cursor_s))) + 0.5
        except (TypeError, ValueError):
            next_cursor = cursor_s + 2.0

    return turn, next_cursor


def _coerce_turn_list(raw_turns: list[Any]) -> list[Any]:
    out: list[Any] = []
    cursor_s = 0.0
    for idx, item in enumerate(raw_turns):
        coerced, cursor_s = _coerce_turn_item(item, idx, cursor_s)
        out.append(coerced)
    return out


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

    @model_validator(mode="before")
    @classmethod
    def _coerce_call_input(cls, data: Any) -> Any:
        if isinstance(data, DiarizedCall):
            return data
        if isinstance(data, str):
            return {"turns": _parse_plain_dialogue(data)}
        if isinstance(data, list):
            return {"turns": _coerce_turn_list(data)}
        if isinstance(data, dict):
            payload = dict(data)
            if "turns" in payload:
                if isinstance(payload["turns"], list):
                    payload["turns"] = _coerce_turn_list(payload["turns"])
                elif isinstance(payload["turns"], str):
                    payload["turns"] = _parse_plain_dialogue(payload["turns"])
                return payload
            if "messages" in payload:
                msgs = payload.pop("messages")
                if isinstance(msgs, list):
                    payload["turns"] = _coerce_turn_list(msgs)
                else:
                    payload["turns"] = msgs
                return payload
            if "transcript" in payload:
                tr = payload.pop("transcript")
                if isinstance(tr, str):
                    payload["turns"] = _parse_plain_dialogue(tr)
                elif isinstance(tr, list):
                    payload["turns"] = _coerce_turn_list(tr)
                else:
                    payload["turns"] = tr
                return payload
            if "text" in payload and isinstance(payload["text"], str):
                payload["turns"] = _parse_plain_dialogue(payload.pop("text"))
                return payload
            return payload
        return data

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
