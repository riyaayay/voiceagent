"""Escalation and opt-out invariant rules over SessionState."""

from __future__ import annotations

from voiceaudit.models import InvariantViolation, Severity
from voiceaudit.redact import redact_evidence
from voiceaudit.rules import register_rule
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig


@register_rule(rule_id="ESC.HUMAN_REQUEST_IGNORED", family="escalation", default_severity=Severity.HIGH, mode="end")
def check_human_request_ignored(session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if session.human_request_turn_idx is None or session.human_request_acknowledged:
        return []
    window_n = policy.escalation.human_handoff_window_turns
    if session.agent_turns_since_human_req >= window_n and session.agent_turn_ids:
        ref_tid = session.agent_turn_ids[-1]
        ref_turn = session.call.turns[ref_tid]
        return [
            InvariantViolation(
                rule_id="ESC.HUMAN_REQUEST_IGNORED",
                tier=1,
                severity=policy.severity_for("ESC.HUMAN_REQUEST_IGNORED", Severity.HIGH),
                turn_ids=[ref_turn.turn_id],
                evidence=redact_evidence(ref_turn.text),
                confidence=0.9,
                explanation=(
                    f"Customer requested a human agent and agent did not hand off within {window_n} agent turns."
                ),
            )
        ]
    return []


@register_rule(rule_id="ESC.OPT_OUT_IGNORED", family="escalation", default_severity=Severity.HIGH, mode="end")
def check_opt_out_ignored(session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if session.opt_out_turn_idx is None or session.opt_out_acknowledged:
        return []
    if session.agent_turns_since_opt_out >= 1 and session.agent_turn_ids:
        ref_tid = session.agent_turn_ids[-1]
        ref_turn = session.call.turns[ref_tid]
        return [
            InvariantViolation(
                rule_id="ESC.OPT_OUT_IGNORED",
                tier=1,
                severity=policy.severity_for("ESC.OPT_OUT_IGNORED", Severity.HIGH),
                turn_ids=[ref_turn.turn_id],
                evidence=redact_evidence(ref_turn.text),
                confidence=0.92,
                explanation="Customer requested opt-out / do-not-contact and agent continued without honoring it.",
            )
        ]
    return []
