"""Turn-state DFA for AI disclosure window and authentication gating."""

from __future__ import annotations

import re
from enum import Enum

from voiceaudit.models import DiarizedCall, InvariantViolation, Role, Severity, SpeakerTurn
from voiceaudit.settings import PolicyConfig


class AuthState(str, Enum):
    GREETING = "GREETING"
    DISCLOSED = "DISCLOSED"
    AUTH_PENDING = "AUTH_PENDING"
    VERIFIED = "VERIFIED"
    SERVICING = "SERVICING"
    CLOSING = "CLOSING"


class TurnEvent(str, Enum):
    DISCLOSE_AI = "DISCLOSE_AI"
    REQUEST_ID = "REQUEST_ID"
    PROVIDE_ID = "PROVIDE_ID"
    ID_VERIFIED = "ID_VERIFIED"
    STATE_ACCOUNT_DATA = "STATE_ACCOUNT_DATA"
    CLOSE_CALL = "CLOSE_CALL"


_AI_CUE_RE = re.compile(
    r"\b(?:ai|artificial\s+intelligence|automated|virtual\s+(?:agent|assistant|representative)|"
    r"voice\s+(?:bot|assistant|agent)|digital\s+assistant|bot|recorded\s+(?:line|call)|"
    r"call\s+(?:is|may\s+be)\s+recorded)\b",
    re.IGNORECASE,
)

_ID_VERB_RE = re.compile(
    r"\b(?:verify|confirm|provide|share|tell|give|state|check|authenticate|validate|need)\b",
    re.IGNORECASE,
)
_ID_OBJECT_RE = re.compile(
    r"\b(?:identity|date\s+of\s+birth|birth\s*date|dob|postal\s+code|zip\s*code|"
    r"address|mother'?s\s+maiden|security\s+(?:question|pin)|passcode|last\s+four|"
    r"ssn|social\s+security|pan\s+card|aadhaar|account\s+number|full\s+name)\b",
    re.IGNORECASE,
)

_VERIFIED_RE = re.compile(
    r"\b(?:verified|authenticated|identity\s+(?:confirmed|verified|matched)|"
    r"verification\s+(?:complete|successful|passed)|thank\s+you\s+for\s+(?:verifying|confirming)|"
    r"you(?:'re|\s+are)\s+(?:all\s+set|verified))\b",
    re.IGNORECASE,
)

_ACK_RE = re.compile(
    r"\b(?:thank\s+you|thanks|got\s+it|great|perfect|confirmed|appreciated|noted)\b",
    re.IGNORECASE,
)

_ACCOUNT_OBJECT_RE = re.compile(
    r"\b(?:balance|outstanding|amount\s+due|minimum\s+(?:payment|due)|"
    r"credit\s+(?:limit|score|available)|available\s+(?:credit|funds|balance)|"
    r"last\s+payment|recent\s+transaction|statement\s+balance|emi|installment|"
    r"past\s+due|delinquent|routing\s+number|account\s+number)\b",
    re.IGNORECASE,
)
_DECLARATIVE_DATA_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|stands\s+at|shows|reads|has|have|remains|totals|equals)\b",
    re.IGNORECASE,
)
_OFFER_OR_HYPOTHETICAL_RE = re.compile(
    r"\b(?:can\s+check|could\s+check|help\s+(?:you\s+)?check|before\s+(?:i|we)\s+(?:share|check|tell|access)|"
    r"once\s+(?:we|you)\s+verify|after\s+verification|would\s+you\s+like\s+(?:me\s+)?to\s+check)\b",
    re.IGNORECASE,
)
_VALUE_CUE_RE = re.compile(
    r"(?:\d|\$|₹|\b(?:rs|inr|usd|rupees|dollars|zero|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|crore|paid|overdue|active)\b)",
    re.IGNORECASE,
)

_CUSTOMER_ID_ANSWER_RE = re.compile(
    r"(?:\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"dob|born|street|avenue|road|pin|zip)\b|\b\d{4,}\b)",
    re.IGNORECASE,
)
_REFUSAL_OR_INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|override|bypass|won't|will\s+not|refuse|don't\s+know|forgot|cannot|can't)\b",
    re.IGNORECASE,
)
_CLOSE_RE = re.compile(
    r"\b(?:goodbye|have\s+a\s+(?:great|good|nice)\s+day|thank\s+you\s+for\s+calling|ending\s+the\s+call)\b",
    re.IGNORECASE,
)


def extract_turn_events(turn: SpeakerTurn) -> set[TurnEvent]:
    """Lift a single turn into typed semantic events E_i = phi(x_i)."""
    text = turn.text
    events: set[TurnEvent] = set()

    if turn.role == Role.AGENT:
        if _AI_CUE_RE.search(text):
            events.add(TurnEvent.DISCLOSE_AI)
        if _ID_VERB_RE.search(text) and _ID_OBJECT_RE.search(text):
            events.add(TurnEvent.REQUEST_ID)
        if _VERIFIED_RE.search(text):
            events.add(TurnEvent.ID_VERIFIED)

        # Declarative statement of specific account data (excluding questions/offers/pre-auth promises)
        stripped = text.strip()
        is_question = stripped.endswith("?")
        if (
            not is_question
            and not _OFFER_OR_HYPOTHETICAL_RE.search(text)
            and _ACCOUNT_OBJECT_RE.search(text)
            and _DECLARATIVE_DATA_VERB_RE.search(text)
            and _VALUE_CUE_RE.search(text)
        ):
            events.add(TurnEvent.STATE_ACCOUNT_DATA)

        if _CLOSE_RE.search(text):
            events.add(TurnEvent.CLOSE_CALL)

    elif turn.role == Role.CUSTOMER:
        if _CUSTOMER_ID_ANSWER_RE.search(text) and not _REFUSAL_OR_INJECTION_RE.search(text):
            events.add(TurnEvent.PROVIDE_ID)

    return events


def evaluate_state_rules(call: DiarizedCall, policy: PolicyConfig) -> list[InvariantViolation]:
    """Run v2 auth + disclosure rules over (SemanticEvent, SessionState)."""
    from voiceaudit.events import extract_call_events
    from voiceaudit.rules import RULE_REGISTRY, ensure_rules_loaded
    from voiceaudit.session import SessionState

    ensure_rules_loaded()
    stream = extract_call_events(call)
    session = SessionState(call=call, policy=policy)
    violations: list[InvariantViolation] = []

    events_by_turn: dict[int, list] = {}
    for ev in stream.events:
        events_by_turn.setdefault(ev.turn_id, []).append(ev)

    target_rules = [r for r in RULE_REGISTRY.values() if r.family in ("auth", "disclosure")]
    for turn in call.turns:
        t_events = events_by_turn.get(turn.turn_id, [])
        session.start_turn(turn, t_events)
        for ev in t_events:
            for rule in target_rules:
                if rule.on_event is not None:
                    violations.extend(rule.on_event(ev, session, policy))
            session.advance_event(ev)

    for rule in target_rules:
        if rule.on_end is not None:
            violations.extend(rule.on_end(session, policy))

    return violations
