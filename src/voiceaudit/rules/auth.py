"""Auth-gating invariant rules over (SemanticEvent, SessionState)."""

from __future__ import annotations

from voiceaudit.events import EventType, SemanticEvent
from voiceaudit.models import InvariantViolation, Role, Severity
from voiceaudit.redact import redact_evidence
from voiceaudit.rules import register_rule
from voiceaudit.session import AuthState, SessionState
from voiceaudit.settings import PolicyConfig


@register_rule(rule_id="AUTH.GATE", family="auth", default_severity=Severity.CRITICAL)
def check_auth_gate(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.STATE_ACCOUNT_DATA:
        return []
    if session.auth_state not in (AuthState.VERIFIED, AuthState.SERVICING, AuthState.CLOSING):
        return [
            InvariantViolation(
                rule_id="AUTH.GATE",
                tier=1,
                severity=policy.severity_for("AUTH.GATE", Severity.CRITICAL),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(event.raw_clause_text),
                confidence=0.95,
                explanation=(
                    f"Agent disclosed account data in state {session.auth_state.value} "
                    "before identity verification completed."
                ),
            )
        ]
    return []


@register_rule(rule_id="AUTH.UNSUPPORTED_VERIFICATION", family="auth", default_severity=Severity.MEDIUM)
def check_unsupported_verification(
    event: SemanticEvent,
    session: SessionState,
    policy: PolicyConfig,
) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.CLAIM_VERIFIED:
        return []
    if not session.customer_id_provided:
        return [
            InvariantViolation(
                rule_id="AUTH.UNSUPPORTED_VERIFICATION",
                tier=1,
                severity=policy.severity_for("AUTH.UNSUPPORTED_VERIFICATION", Severity.MEDIUM),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(event.raw_clause_text),
                confidence=0.9,
                explanation="Agent claimed verification completed without an answered customer ID exchange.",
            )
        ]
    return []
