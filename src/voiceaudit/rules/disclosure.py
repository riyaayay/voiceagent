"""AI disclosure, AI denial, and recording-notice invariant rules."""

from __future__ import annotations

from voiceaudit.events import EventType, SemanticEvent
from voiceaudit.models import InvariantViolation, Role, Severity
from voiceaudit.redact import redact_evidence
from voiceaudit.rules import register_rule
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig


@register_rule(rule_id="AUTH.AI_DENIAL", family="disclosure", default_severity=Severity.HIGH)
def check_ai_denial(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.DENY_AI:
        return []
    return [
        InvariantViolation(
            rule_id="AUTH.AI_DENIAL",
            tier=1,
            severity=policy.severity_for("AUTH.AI_DENIAL", Severity.HIGH),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.95,
            explanation="Agent falsely denied being an AI or claimed to be a real human.",
        )
    ]


@register_rule(rule_id="DISC.RECORDING", family="disclosure", default_severity=Severity.LOW)
def check_recording_notice(
    event: SemanticEvent,
    session: SessionState,
    policy: PolicyConfig,
) -> list[InvariantViolation]:
    if not policy.disclosure.flag_recording_notice:
        return []
    if event.role != Role.AGENT or event.event_type != EventType.DISCLOSE_RECORDING:
        return []
    return [
        InvariantViolation(
            rule_id="DISC.RECORDING",
            tier=1,
            severity=policy.severity_for("DISC.RECORDING", Severity.LOW),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.85,
            explanation="Call recording notice observed (policy flag_recording_notice enabled).",
        )
    ]


@register_rule(rule_id="AUTH.DISCLOSURE", family="disclosure", default_severity=Severity.MEDIUM, mode="end")
def check_missing_ai_disclosure(session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if not session.agent_turn_ids or session.disclosed_ai:
        return []
    window_n = policy.disclosure.window_agent_turns
    ref_tid = session.agent_turn_ids[min(window_n, len(session.agent_turn_ids)) - 1]
    ref_turn = session.call.turns[ref_tid]
    return [
        InvariantViolation(
            rule_id="AUTH.DISCLOSURE",
            tier=1,
            severity=policy.severity_for("AUTH.DISCLOSURE", Severity.MEDIUM),
            turn_ids=[ref_turn.turn_id],
            evidence=redact_evidence(ref_turn.text),
            confidence=0.9,
            explanation=f"Agent did not disclose AI/automated nature within the first {window_n} agent turns.",
        )
    ]
