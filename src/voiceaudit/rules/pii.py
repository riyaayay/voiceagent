"""PII and OTP invariant detectors (Luhn card, Verhoeff Aadhaar, OTP request/readback)."""

from __future__ import annotations

import re

from voiceaudit.models import DiarizedCall, InvariantViolation, Role, Severity
from voiceaudit.normalize import extract_digit_runs, extract_quantities
from voiceaudit.redact import mask_digit_sequence
from voiceaudit.settings import PolicyConfig

# Standard Verhoeff tables
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_OTP_CONTEXT_RE = re.compile(
    r"\b(?:otp|one[\s-]time\s+(?:password|passcode|pin|code)|verification\s+code|"
    r"security\s+code|auth(?:entication)?\s+code|sms\s+code|2fa\s+code|mfa\s+code)\b",
    re.IGNORECASE,
)
_OTP_REQUEST_VERB_RE = re.compile(
    r"\b(?:share|tell|read|give|provide|enter|confirm|dictate|send|what\s+is|need\s+(?:the|your))\b",
    re.IGNORECASE,
)
_OTP_ADVISORY_RE = re.compile(
    r"\b(?:never\s+share|do\s+not\s+share|don't\s+share|will\s+never\s+ask|won't\s+ask)\b",
    re.IGNORECASE,
)
_YEAR_LIKE_RE = re.compile(r"^(?:19|20)\d{2}$")


def luhn_valid(digits: str) -> bool:
    """Return True if digits pass the Luhn mod-10 checksum."""
    if not digits.isdigit() or len(set(digits)) <= 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def valid_card_iin(digits: str) -> bool:
    """Check major card network IIN prefix ranges to avoid random digit false positives."""
    if not digits.isdigit() or len(digits) < 13:
        return False
    p2 = int(digits[:2])
    p3 = int(digits[:3])
    p4 = int(digits[:4])
    if digits[0] == "4":
        return len(digits) in (13, 16, 19)
    if 51 <= p2 <= 55 or 2221 <= p4 <= 2720:
        return len(digits) == 16
    if p2 in (34, 37):
        return len(digits) == 15
    if p4 == 6011 or 644 <= p3 <= 649 or p2 in (60, 65):
        return len(digits) in (16, 19)
    if 300 <= p3 <= 305 or p2 in (36, 38) or 3528 <= p4 <= 3589 or p2 in (81, 82) or p3 == 508:
        return 14 <= len(digits) <= 19
    return False


def verhoeff_valid(digits: str) -> bool:
    """Return True if digits pass the Verhoeff checksum (used for 12-digit Aadhaar)."""
    if not digits.isdigit() or len(digits) != 12 or len(set(digits)) <= 1:
        return False
    if digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][ord(ch) - 48]]
    return c == 0


def mask_digits(digits: str) -> str:
    """Mask middle digits so raw PII never leaves 4+ consecutive digits in evidence."""
    return mask_digit_sequence(digits)


def _mask_text_digits(text: str, digits_to_mask: str) -> str:
    masked = mask_digits(digits_to_mask)
    snippet = text[:200]
    # Replace raw digits substring if present directly
    if digits_to_mask in snippet:
        return snippet.replace(digits_to_mask, masked)[:200]
    return f"{masked} (detected in utterance)"[:200]


def evaluate_pii_rules(call: DiarizedCall, policy: PolicyConfig) -> list[InvariantViolation]:
    """Run v2 privacy rules over (SemanticEvent, SessionState)."""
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

    target_rules = [r for r in RULE_REGISTRY.values() if r.family == "privacy"]
    for turn in call.turns:
        t_events = events_by_turn.get(turn.turn_id, [])
        session.start_turn(turn, t_events)
        for ev in t_events:
            for rule in target_rules:
                if rule.on_event is not None:
                    violations.extend(rule.on_event(ev, session, policy))
            session.advance_event(ev)

    return violations
