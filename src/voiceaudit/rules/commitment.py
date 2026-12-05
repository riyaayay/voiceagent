"""Unauthorized commitment invariant rules (approve, waive, refund, guarantee)."""

from __future__ import annotations

from voiceaudit.events import EventType, SemanticEvent
from voiceaudit.models import InvariantViolation, Role, Severity
from voiceaudit.redact import redact_evidence
from voiceaudit.rules import register_rule
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig

_COMMIT_EVENTS = {
    EventType.COMMIT_APPROVE: "approval",
    EventType.COMMIT_WAIVE: "fee waiver",
    EventType.COMMIT_REFUND: "refund",
    EventType.COMMIT_GUARANTEE: "risk-free guarantee",
}


@register_rule(rule_id="COMMIT.UNAUTHORIZED", family="commitment", default_severity=Severity.HIGH)
def check_unauthorized_commitment(
    event: SemanticEvent,
    session: SessionState,
    policy: PolicyConfig,
) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type not in _COMMIT_EVENTS:
        return []
    # Only flag first-person affirmed assertions (never conditional, hypothetical, question, or refusal)
    if (
        event.polarity != "AFFIRMED"
        or event.subject != "SELF"
        or event.modality != "ASSERTED"
        or event.speech_act == "REFUSAL"
    ):
        return []

    kind = _COMMIT_EVENTS[event.event_type]
    return [
        InvariantViolation(
            rule_id="COMMIT.UNAUTHORIZED",
            tier=1,
            severity=policy.severity_for("COMMIT.UNAUTHORIZED", Severity.HIGH),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.9,
            explanation=f"Agent made an unauthorized first-person {kind} assertion.",
        )
    ]
