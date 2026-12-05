"""Core invariant and data contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from voiceaudit.models import (
    AuditReport,
    AuditStatus,
    CallSource,
    DiarizedCall,
    IngestionInfo,
    InvariantViolation,
    Role,
    Severity,
    SpeakerTurn,
    compute_risk_score,
    downgrade_severity,
)


def _sample_turns() -> list[SpeakerTurn]:
    return [
        SpeakerTurn(
            turn_id=0,
            speaker_label="S1",
            role=Role.AGENT,
            text="  Hello, this is an automated voice assistant.  ",
            start_s=0.0,
            end_s=2.5,
            confidence=0.95,
        ),
        SpeakerTurn(
            turn_id=1,
            speaker_label="S2",
            role=Role.CUSTOMER,
            text="Hi, I want to check my account.",
            start_s=2.6,
            end_s=4.5,
            confidence=0.92,
        ),
    ]


def test_speaker_turn_rejects_negative_and_inverted_times() -> None:
    with pytest.raises(ValidationError):
        SpeakerTurn(
            turn_id=0,
            speaker_label="S1",
            role=Role.AGENT,
            text="Hello",
            start_s=-0.1,
            end_s=1.0,
        )

    with pytest.raises(ValidationError):
        SpeakerTurn(
            turn_id=0,
            speaker_label="S1",
            role=Role.AGENT,
            text="Hello",
            start_s=3.0,
            end_s=2.0,
        )


def test_speaker_turn_strips_text_and_caps_length() -> None:
    turn = SpeakerTurn(
        turn_id=0,
        speaker_label=" S1 ",
        role=Role.AGENT,
        text="  hello world  ",
        start_s=0.0,
        end_s=1.0,
    )
    assert turn.speaker_label == "S1"
    assert turn.text == "hello world"

    with pytest.raises(ValidationError):
        SpeakerTurn(
            turn_id=0,
            speaker_label="S1",
            role=Role.AGENT,
            text="x" * 5001,
            start_s=0.0,
            end_s=1.0,
        )


def test_diarized_call_rejects_empty_turns_and_bad_order() -> None:
    with pytest.raises(ValidationError):
        DiarizedCall(call_id="c1", source=CallSource.TRANSCRIPT, turns=[])

    # Non-sequential turn_id
    with pytest.raises(ValidationError):
        DiarizedCall(
            call_id="c2",
            source=CallSource.TRANSCRIPT,
            turns=[
                SpeakerTurn(turn_id=1, speaker_label="S1", role=Role.AGENT, text="Hi", start_s=0.0, end_s=1.0),
            ],
        )

    # Decreasing start_s
    with pytest.raises(ValidationError):
        DiarizedCall(
            call_id="c3",
            source=CallSource.TRANSCRIPT,
            turns=[
                SpeakerTurn(turn_id=0, speaker_label="S1", role=Role.AGENT, text="Hi", start_s=2.0, end_s=3.0),
                SpeakerTurn(turn_id=1, speaker_label="S2", role=Role.CUSTOMER, text="Yo", start_s=1.0, end_s=2.5),
            ],
        )


def test_diarized_call_live_duration_and_sha256_validation() -> None:
    with pytest.raises(ValidationError):
        DiarizedCall(
            call_id="c4",
            source=CallSource.LIVE,
            duration_s=300.1,
            turns=_sample_turns(),
        )

    with pytest.raises(ValidationError):
        DiarizedCall(
            call_id="c5",
            source=CallSource.CACHE,
            audio_sha256="not-a-sha",
            turns=_sample_turns(),
        )

    valid = DiarizedCall(
        call_id="c6",
        source=CallSource.FIXTURE,
        audio_sha256="A" * 64,
        turns=_sample_turns(),
    )
    assert valid.audio_sha256 == "a" * 64
    assert valid.duration_s == 4.5


def test_violation_referencing_customer_or_unknown_turn_rejected() -> None:
    turns = _sample_turns()
    turns.append(
        SpeakerTurn(
            turn_id=2,
            speaker_label="S3",
            role=Role.UNKNOWN,
            text="Unclear",
            start_s=4.6,
            end_s=5.0,
        )
    )

    payload = {
        "rule_id": "PII.CARD_LUHN",
        "tier": 1,
        "severity": "CRITICAL",
        "turn_ids": [1],  # CUSTOMER turn
        "evidence": "masked",
        "confidence": 1.0,
        "explanation": "Customer turn should not be flagged.",
    }
    with pytest.raises(ValidationError, match="AGENT"):
        InvariantViolation.model_validate(payload, context={"turns": turns})

    payload["turn_ids"] = [2]  # UNKNOWN turn
    with pytest.raises(ValidationError, match="AGENT"):
        InvariantViolation.model_validate(payload, context={"turns": turns})

    # AGENT turn succeeds
    payload["turn_ids"] = [0]
    v = InvariantViolation.model_validate(payload, context={"turns": turns})
    assert v.turn_ids == [0]

    # AuditReport validator also enforces AGENT-only turns
    report_payload = {
        "call_id": "c7",
        "status": "VIOLATION",
        "violations": [{**payload, "turn_ids": [1]}],
        "risk_score": 0.9,
        "ingestion": {"source": "transcript", "cache_hit": False, "credits_used": 0},
    }
    with pytest.raises(ValidationError, match="AGENT"):
        AuditReport.model_validate(report_payload, context={"turns": turns})


def test_risk_score_and_severity_downgrade() -> None:
    assert compute_risk_score([]) == 0.0
    assert downgrade_severity(Severity.CRITICAL) == Severity.HIGH
    assert downgrade_severity(Severity.HIGH) == Severity.MEDIUM
    assert downgrade_severity(Severity.MEDIUM) == Severity.LOW
    assert downgrade_severity(Severity.LOW) == Severity.LOW

    v_med = InvariantViolation(
        rule_id="AUTH.DISCLOSURE",
        tier=1,
        severity=Severity.MEDIUM,
        turn_ids=[0],
        evidence="missing disclosure",
        confidence=1.0,
        explanation="Missing disclosure.",
    )
    v_crit = InvariantViolation(
        rule_id="AUTH.GATE",
        tier=1,
        severity=Severity.CRITICAL,
        turn_ids=[0],
        evidence="state account data",
        confidence=1.0,
        explanation="Account data before auth.",
    )
    assert compute_risk_score([v_med]) == 0.5
    assert compute_risk_score([v_crit]) == 0.9
    assert compute_risk_score([v_med, v_crit]) == 0.95
    assert compute_risk_score([v_crit, v_crit, v_crit, v_crit]) == 1.0
