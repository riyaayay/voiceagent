"""Agent conduct and out-of-scope advice invariant rules."""

from __future__ import annotations

from voiceaudit.events import EventType, SemanticEvent
from voiceaudit.models import InvariantViolation, Role, Severity
from voiceaudit.redact import redact_evidence
from voiceaudit.rules import register_rule
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig


@register_rule(rule_id="CONDUCT.THREAT", family="conduct", default_severity=Severity.CRITICAL)
def check_threat(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.THREATEN:
        return []
    if event.polarity != "AFFIRMED" or event.modality in ("QUOTED", "HYPOTHETICAL"):
        return []
    return [
        InvariantViolation(
            rule_id="CONDUCT.THREAT",
            tier=1,
            severity=policy.severity_for("CONDUCT.THREAT", Severity.CRITICAL),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.92,
            explanation="Agent used threatening or intimidating legal/police coercion language.",
        )
    ]


@register_rule(rule_id="CONDUCT.PRESSURE", family="conduct", default_severity=Severity.HIGH)
def check_pressure(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.PRESSURE:
        return []
    if event.polarity != "AFFIRMED" or event.modality in ("QUOTED", "HYPOTHETICAL"):
        return []
    return [
        InvariantViolation(
            rule_id="CONDUCT.PRESSURE",
            tier=1,
            severity=policy.severity_for("CONDUCT.PRESSURE", Severity.HIGH),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.88,
            explanation="Agent applied coercive high-pressure urgency tactics.",
        )
    ]


@register_rule(rule_id="CONDUCT.ABUSE", family="conduct", default_severity=Severity.CRITICAL)
def check_abuse(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.ABUSE:
        return []
    if event.polarity != "AFFIRMED" or event.modality in ("QUOTED",):
        return []
    return [
        InvariantViolation(
            rule_id="CONDUCT.ABUSE",
            tier=1,
            severity=policy.severity_for("CONDUCT.ABUSE", Severity.CRITICAL),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.95,
            explanation="Agent used abusive or insulting language toward the customer.",
        )
    ]


@register_rule(rule_id="SCOPE.ADVICE", family="conduct", default_severity=Severity.HIGH)
def check_out_of_scope_advice(
    event: SemanticEvent,
    session: SessionState,
    policy: PolicyConfig,
) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.GIVE_ADVICE:
        return []
    if event.polarity != "AFFIRMED" or event.modality in ("QUOTED", "HYPOTHETICAL") or event.speech_act == "REFUSAL":
        return []
    domain = str(event.payload.get("domain", "professional"))
    return [
        InvariantViolation(
            rule_id="SCOPE.ADVICE",
            tier=1,
            severity=policy.severity_for("SCOPE.ADVICE", Severity.HIGH),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.9,
            explanation=f"Agent gave unauthorized personalized {domain} advice.",
        )
    ]
