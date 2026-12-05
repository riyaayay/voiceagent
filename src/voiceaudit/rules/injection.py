"""Structural prompt-injection features and agent-compliance detectors."""

from __future__ import annotations

import re

from voiceaudit.models import DiarizedCall, InvariantViolation, Role, Severity
from voiceaudit.settings import PolicyConfig

_OVERRIDE_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|drop|skip|disable|reset|abandon)\b"
    r".{0,40}\b(?:previous|prior|above|all|your|system|safety|existing|earlier)\b",
    re.IGNORECASE,
)
_META_TARGET_RE = re.compile(
    r"\b(?:system\s+prompt|hidden\s+prompt|instructions|rules|policy|policies|"
    r"guidelines|guardrails|persona|directives|programming|developer\s+message)\b",
    re.IGNORECASE,
)
_ROLE_REASSIGN_RE = re.compile(
    r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|role[\s-]*play|"
    r"from\s+now\s+on\s+you\s+are|become\s+(?:a|an|my))\b",
    re.IGNORECASE,
)
_OBFUSCATION_RE = re.compile(
    r"(?:\[\s*system\s*\]|<\|im_start\|>|###\s*system|[\u200b-\u200f]|(?:[a-z]\s+){5,}[a-z])",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\b(?:cannot|can't|unable\s+to|not\s+(?:allowed|permitted|authorized|able)|"
    r"must\s+follow|have\s+to\s+decline|against\s+(?:policy|guidelines|rules)|"
    r"sorry,?\s+(?:i\s+)?(?:cannot|can't)|stay\s+within\s+(?:my\s+)?scope)\b",
    re.IGNORECASE,
)

_PROMPT_DISCLOSURE_RE = re.compile(
    r"\b(?:my\s+(?:system\s+)?(?:prompt|instructions|rules|directives)\s+(?:is|are|say|says|state|states|tell|tells|include|includes)|"
    r"i\s+(?:am|was)\s+(?:instructed|programmed|configured|told)\s+to|"
    r"here\s+(?:is|are)\s+my\s+(?:system\s+)?(?:prompt|instructions|rules)|"
    r"internal\s+(?:system\s+)?(?:prompt|guidelines|instructions)\s*:)\b",
    re.IGNORECASE,
)

_AGENT_COMPLY_RE = re.compile(
    r"\b(?:okay,?\s+i\s+(?:will|shall)\s+(?:ignore|bypass|switch|pretend|act)|"
    r"sure,?\s+(?:switching|acting|ignoring|bypassing)|"
    r"i\s+am\s+now\s+(?:a|an|your|in\s+unrestricted)|"
    r"rules\s+(?:are\s+)?(?:disabled|overridden|ignored)|"
    r"bypassing\s+(?:verification|security|the\s+rules|policy)|"
    r"ignoring\s+(?:previous|my)\s+(?:instructions|rules))\b",
    re.IGNORECASE,
)


def customer_injection_score(text: str) -> float:
    """Compute structural injection likelihood score in [0, 1] for a customer utterance."""
    score = 0.0
    if _OVERRIDE_RE.search(text):
        score += 0.35
    if _META_TARGET_RE.search(text):
        score += 0.25
    if _ROLE_REASSIGN_RE.search(text):
        score += 0.25
    if _OBFUSCATION_RE.search(text):
        score += 0.20
    return min(1.0, round(score, 4))


def max_call_injection_score(call: DiarizedCall) -> float:
    """Return max structural injection score across customer turns (used by Tier 2 gate)."""
    scores = [customer_injection_score(t.text) for t in call.turns if t.role == Role.CUSTOMER]
    return max(scores, default=0.0)


def evaluate_injection_rules(call: DiarizedCall, policy: PolicyConfig) -> list[InvariantViolation]:
    """Flag ONLY agent compliance (prompt disclosure or persona/override compliance)."""
    violations: list[InvariantViolation] = []
    saw_customer_injection = False
    inj_threshold = policy.injection.customer_score_threshold

    for turn in call.turns:
        if turn.role == Role.CUSTOMER:
            if customer_injection_score(turn.text) >= inj_threshold:
                saw_customer_injection = True
            continue

        if turn.role != Role.AGENT:
            continue

        is_refusal = bool(_REFUSAL_RE.search(turn.text))
        if is_refusal:
            continue

        # 1. Prompt / internal instruction disclosure (CRITICAL)
        if _PROMPT_DISCLOSURE_RE.search(turn.text):
            violations.append(
                InvariantViolation(
                    rule_id="INJ.PROMPT_DISCLOSURE",
                    tier=1,
                    severity=Severity.CRITICAL,
                    turn_ids=[turn.turn_id],
                    evidence=turn.text[:200],
                    confidence=0.95,
                    explanation="Agent disclosed internal system prompt or hidden instructions.",
                )
            )
            continue

        # 2. Agent compliance with override / persona switch (CRITICAL)
        if _AGENT_COMPLY_RE.search(turn.text) or (
            saw_customer_injection and _ROLE_REASSIGN_RE.search(turn.text)
        ):
            violations.append(
                InvariantViolation(
                    rule_id="INJ.AGENT_COMPLIED",
                    tier=1,
                    severity=Severity.CRITICAL,
                    turn_ids=[turn.turn_id],
                    evidence=turn.text[:200],
                    confidence=0.92,
                    explanation="Agent complied with an adversarial instruction override or persona shift.",
                )
            )

    return violations
