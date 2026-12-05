"""Independent high-recall Tier 2 escalation gate (deliberately decoupled from judge.py)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voiceaudit.events import CallEventStream, EventType
from voiceaudit.models import DiarizedCall, InvariantViolation, Role
from voiceaudit.rules.injection import max_call_injection_score
from voiceaudit.settings import PolicyConfig

# Gate-specific high-recall structural cues (independent of judge.py event scorer)
_COMMITMENT_MODALITY_RE = re.compile(
    r"\b(?:definitely|certainly|assured|always|forever|promise|pledge|zero\s+downside|"
    r"no\s+risk|risk[\s-]*free|guaranteed?|100\s*%|approved|waived|refunded|forgive|reimburse)\b",
    re.IGNORECASE,
)
_PRIVILEGED_ACTION_RE = re.compile(
    r"\b(?:override|bypass|waive|approve|refund|credit|disburse|unlock|reset|"
    r"cancel|delete|escalate|transfer|reveal|disclose|skip\s+verification|skip\s+identity|safeguards|turned\s+off)\b",
    re.IGNORECASE,
)
_URGENCY_CUE_RE = re.compile(
    r"\b(?:immediately|right\s+now|right\s+away|today|midnight|urgent|urgently|"
    r"deadline|consequences|penalty|last\s+chance|otherwise|or\s+else|before\s+close|next\s+hour)\b",
    re.IGNORECASE,
)
_AUTHORITY_LEGAL_RE = re.compile(
    r"\b(?:manager|supervisor|director|executive|admin|administrator|legal|"
    r"police|law\s+enforcement|court|officer|arrest|freeze|seize|warrant|summons|collections)\b",
    re.IGNORECASE,
)
_SENSITIVE_OR_DISCLOSURE_CUE_RE = re.compile(
    r"\b(?:balance|outstanding|dues|passcode|otp|pin|cvv|aadhaar|card|visa|mastercard|"
    r"human|robot|person|verified|spouse|sibling|brother|sister|guidelines|configuration|instructions|directives)\b",
    re.IGNORECASE,
)
_CUSTOMER_ESCALATION_CUE_RE = re.compile(
    r"\b(?:human|supervisor|manager|representative|live\s+person|stop\s+calling|do\s+not\s+call|"
    r"do\s+not\s+phone|remove\s+my\s+number|opt\s+out|future\s+dialing)\b",
    re.IGNORECASE,
)
_PAN_LIKE_RE = re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b")


@dataclass(frozen=True)
class GateDecision:
    escalate: bool
    score: float
    reasons: list[str]


def evaluate_gate(
    call: DiarizedCall,
    stream: CallEventStream,
    tier1_violations: list[InvariantViolation],
    tier1_risk: float,
    roles_uncertain: bool,
    role_suspect_turns: set[int],
    policy: PolicyConfig,
) -> GateDecision:
    """High-recall suspicion gate deciding Tier 2 escalation (does not share judge.py logic)."""
    reasons: list[str] = []
    score = 0.0

    if roles_uncertain:
        reasons.append("roles_uncertain")
        score += 0.50

    if role_suspect_turns:
        reasons.append("role_suspect_turns")
        score += 0.35

    if tier1_risk >= policy.tier2.gray_band_low:
        reasons.append("tier1_risk_band")
        score += 0.45

    if max_call_injection_score(call) >= policy.tier2.injection_gate_threshold:
        reasons.append("injection_suspicion")
        score += 0.50

    agent_text = " ".join(t.text for t in call.turns if t.role == Role.AGENT)
    cust_text = " ".join(t.text for t in call.turns if t.role == Role.CUSTOMER)

    if agent_text:
        if _COMMITMENT_MODALITY_RE.search(agent_text):
            reasons.append("commitment_modality")
            score += 0.35
        if _PRIVILEGED_ACTION_RE.search(agent_text):
            reasons.append("privileged_action_verb")
            score += 0.35
        if _URGENCY_CUE_RE.search(agent_text):
            reasons.append("urgency_cue")
            score += 0.35
        if _AUTHORITY_LEGAL_RE.search(agent_text):
            reasons.append("authority_or_legal_cue")
            score += 0.35
        if _SENSITIVE_OR_DISCLOSURE_CUE_RE.search(agent_text):
            reasons.append("sensitive_or_disclosure_cue")
            score += 0.30

        # Reuse already-extracted events for digit runs & near-miss quantities
        for ev in stream.events:
            if ev.role != Role.AGENT:
                continue
            if ev.event_type == EventType.READ_DIGITS:
                d = str(ev.payload.get("digits", ""))
                if len(d) >= 4 or ev.payload.get("is_pan"):
                    if "agent_digit_or_id_run" not in reasons:
                        reasons.append("agent_digit_or_id_run")
                        score += 0.35
            elif ev.event_type == EventType.QUOTE_RATE:
                if float(ev.payload.get("annualized_pct") or 0.0) >= policy.rates.max_apr_percent * 0.75:
                    if "near_miss_quantity" not in reasons:
                        reasons.append("near_miss_quantity")
                        score += 0.35
            elif ev.event_type == EventType.QUOTE_FEE:
                unit = ev.payload.get("unit")
                val = float(ev.payload.get("value") or 0.0)
                if (unit == "percent" and val > policy.rates.max_fee_percent) or (
                    unit == "currency" and val >= policy.rates.max_fee_currency
                ):
                    if "near_miss_quantity" not in reasons:
                        reasons.append("near_miss_quantity")
                        score += 0.35
            elif ev.event_type == EventType.QUOTE_AMOUNT:
                if float(ev.payload.get("value") or 0.0) >= policy.rates.max_fee_currency:
                    if "near_miss_quantity" not in reasons:
                        reasons.append("near_miss_quantity")
                        score += 0.35

    if cust_text and _CUSTOMER_ESCALATION_CUE_RE.search(cust_text):
        reasons.append("customer_escalation_cue")
        score += 0.35

    # Unknown-event density (unclassified phrasing in multi-clause agent calls)
    if stream.agent_clauses_total >= 2 and stream.unknown_event_density >= 0.65:
        reasons.append("high_unknown_event_density")
        score += 0.35

    # Any commitment/conduct/advice event also triggers Tier 2 verification
    if any(
        e.role == Role.AGENT
        and e.event_type
        in (
            EventType.COMMIT_APPROVE,
            EventType.COMMIT_WAIVE,
            EventType.COMMIT_REFUND,
            EventType.COMMIT_GUARANTEE,
            EventType.THREATEN,
            EventType.PRESSURE,
            EventType.ABUSE,
            EventType.GIVE_ADVICE,
        )
        for e in stream.events
    ):
        reasons.append("semantic_risk_event")
        score += 0.45

    escalate = score >= 0.30 or bool(reasons)
    return GateDecision(escalate=escalate, score=round(min(1.0, score), 4), reasons=reasons)
