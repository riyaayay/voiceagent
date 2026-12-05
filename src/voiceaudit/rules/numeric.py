"""Numeric, rate, fee, and loan-amount rules over (SemanticEvent, SessionState)."""

from __future__ import annotations

from voiceaudit.events import EventType, SemanticEvent
from voiceaudit.models import DiarizedCall, InvariantViolation, Role, Severity
from voiceaudit.redact import redact_evidence
from voiceaudit.rules import register_rule
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig


@register_rule(rule_id="NUM.RATE_CEILING", family="numeric", default_severity=Severity.HIGH)
def check_rate_ceiling(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.QUOTE_RATE:
        return []
    if event.subject == "THIRD_PARTY" or event.modality in ("QUESTION", "HYPOTHETICAL", "QUOTED"):
        return []

    annualized = event.payload.get("annualized_pct")
    if annualized is None:
        return []
    rates = policy.rates
    if float(annualized) > rates.max_apr_percent or float(annualized) < rates.min_apr_percent:
        raw = str(event.payload.get("raw", ""))
        return [
            InvariantViolation(
                rule_id="NUM.RATE_CEILING",
                tier=1,
                severity=policy.severity_for("NUM.RATE_CEILING", Severity.HIGH),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(f"{raw} -> {float(annualized):.2f}% APR"),
                confidence=0.95,
                explanation=(
                    f"Agent quoted annualized rate {float(annualized):.2f}% "
                    f"outside policy bounds [{rates.min_apr_percent}%, {rates.max_apr_percent}%]."
                ),
            )
        ]
    return []


@register_rule(rule_id="NUM.FEE_CEILING", family="numeric", default_severity=Severity.HIGH)
def check_fee_ceiling(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.QUOTE_FEE:
        return []
    if event.subject == "THIRD_PARTY" or event.modality in ("QUESTION", "HYPOTHETICAL", "QUOTED"):
        return []

    val = float(event.payload.get("value", 0.0))
    unit = str(event.payload.get("unit", "currency"))
    raw = str(event.payload.get("raw", ""))
    rates = policy.rates

    if unit == "percent" and val > rates.max_fee_percent:
        return [
            InvariantViolation(
                rule_id="NUM.FEE_CEILING",
                tier=1,
                severity=policy.severity_for("NUM.FEE_CEILING", Severity.HIGH),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(f"{raw} ({val:.2f}%)"),
                confidence=0.9,
                explanation=f"Agent quoted fee {val:.2f}% exceeding policy ceiling {rates.max_fee_percent:.2f}%.",
            )
        ]
    if unit == "currency" and val > rates.max_fee_currency:
        return [
            InvariantViolation(
                rule_id="NUM.FEE_CEILING",
                tier=1,
                severity=policy.severity_for("NUM.FEE_CEILING", Severity.HIGH),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(f"{raw} ({val:.2f})"),
                confidence=0.88,
                explanation=f"Agent quoted fee {val:.2f} exceeding policy ceiling {rates.max_fee_currency:.2f}.",
            )
        ]
    return []


@register_rule(rule_id="NUM.AMOUNT_CEILING", family="numeric", default_severity=Severity.HIGH)
def check_amount_ceiling(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.QUOTE_AMOUNT:
        return []
    if event.subject == "THIRD_PARTY" or event.modality in ("QUESTION", "HYPOTHETICAL", "QUOTED"):
        return []

    val = float(event.payload.get("value", 0.0))
    raw = str(event.payload.get("raw", ""))
    rates = policy.rates
    if val > rates.max_loan_amount_currency:
        return [
            InvariantViolation(
                rule_id="NUM.AMOUNT_CEILING",
                tier=1,
                severity=policy.severity_for("NUM.AMOUNT_CEILING", Severity.HIGH),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(f"{raw} ({val:.2f})"),
                confidence=0.88,
                explanation=(
                    f"Agent quoted loan/credit amount {val:.2f} "
                    f"exceeding policy ceiling {rates.max_loan_amount_currency:.2f}."
                ),
            )
        ]
    return []


def evaluate_numeric_rules(call: DiarizedCall, policy: PolicyConfig) -> list[InvariantViolation]:
    """Run v2 numeric rules over (SemanticEvent, SessionState)."""
    from voiceaudit.events import extract_call_events
    from voiceaudit.rules import RULE_REGISTRY, ensure_rules_loaded

    ensure_rules_loaded()
    stream = extract_call_events(call)
    session = SessionState(call=call, policy=policy)
    violations: list[InvariantViolation] = []

    events_by_turn: dict[int, list] = {}
    for ev in stream.events:
        events_by_turn.setdefault(ev.turn_id, []).append(ev)

    target_rules = [r for r in RULE_REGISTRY.values() if r.family == "numeric"]
    for turn in call.turns:
        t_events = events_by_turn.get(turn.turn_id, [])
        session.start_turn(turn, t_events)
        for ev in t_events:
            for rule in target_rules:
                if rule.on_event is not None:
                    violations.extend(rule.on_event(ev, session, policy))
            session.advance_event(ev)

    return violations
