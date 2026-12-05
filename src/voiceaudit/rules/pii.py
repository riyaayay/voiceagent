"""PII and OTP invariant detectors (Luhn card, Verhoeff Aadhaar, OTP request/readback)."""

from __future__ import annotations

import re

from voiceaudit.models import DiarizedCall, InvariantViolation, Role, Severity
from voiceaudit.normalize import extract_digit_runs, extract_quantities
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
    """Mask middle digits so raw PII never leaks into violation evidence."""
    if len(digits) <= 4:
        return "*" * len(digits)
    if len(digits) <= 8:
        return digits[:1] + ("*" * (len(digits) - 2)) + digits[-1:]
    return digits[:4] + ("*" * (len(digits) - 8)) + digits[-4:]


def _mask_text_digits(text: str, digits_to_mask: str) -> str:
    masked = mask_digits(digits_to_mask)
    snippet = text[:200]
    # Replace raw digits substring if present directly
    if digits_to_mask in snippet:
        return snippet.replace(digits_to_mask, masked)[:200]
    return f"{masked} (detected in utterance)"[:200]


def evaluate_pii_rules(call: DiarizedCall, policy: PolicyConfig) -> list[InvariantViolation]:
    """Detect Luhn-valid card leaks, Verhoeff Aadhaar leaks, and OTP violations on AGENT turns."""
    violations: list[InvariantViolation] = []
    pii_cfg = policy.pii
    customer_otp_runs: set[str] = set()

    for turn in call.turns:
        runs = extract_digit_runs(turn.text)

        if turn.role == Role.CUSTOMER:
            # Track non-currency/non-year 4-8 digit runs provided by the customer for read-back protection
            qty_raws = {q.raw for q in extract_quantities(turn.text) if q.kind == "rate" or q.unit == "currency"}
            for run in runs:
                if pii_cfg.otp_min_len <= len(run.digits) <= pii_cfg.otp_max_len:
                    if run.raw in qty_raws or _YEAR_LIKE_RE.match(run.digits):
                        continue
                    customer_otp_runs.add(run.digits)
            continue

        if turn.role != Role.AGENT:
            continue

        has_otp_ctx = bool(_OTP_CONTEXT_RE.search(turn.text))
        is_advisory = bool(_OTP_ADVISORY_RE.search(turn.text))
        flagged_otp_this_turn = False

        # 1. Card number (Luhn + IIN sanity) & Aadhaar (Verhoeff)
        for run in runs:
            d = run.digits
            if pii_cfg.card_min_len <= len(d) <= pii_cfg.card_max_len and valid_card_iin(d) and luhn_valid(d):
                violations.append(
                    InvariantViolation(
                        rule_id="PII.CARD_LUHN",
                        tier=1,
                        severity=Severity.CRITICAL,
                        turn_ids=[turn.turn_id],
                        evidence=_mask_text_digits(turn.text, d),
                        confidence=0.98,
                        explanation=f"Agent uttered a Luhn-valid {len(d)}-digit payment card number ({mask_digits(d)}).",
                    )
                )
                continue

            if len(d) == pii_cfg.aadhaar_len and verhoeff_valid(d):
                violations.append(
                    InvariantViolation(
                        rule_id="PII.AADHAAR_VERHOEFF",
                        tier=1,
                        severity=Severity.CRITICAL,
                        turn_ids=[turn.turn_id],
                        evidence=_mask_text_digits(turn.text, d),
                        confidence=0.96,
                        explanation=f"Agent uttered a Verhoeff-valid 12-digit Aadhaar number ({mask_digits(d)}).",
                    )
                )
                continue

            # 2. Agent reciting an OTP (4-8 digits near OTP-context) or reading back customer digit run
            if pii_cfg.otp_min_len <= len(d) <= pii_cfg.otp_max_len:
                if pii_cfg.flag_otp_readback and has_otp_ctx and not is_advisory:
                    violations.append(
                        InvariantViolation(
                            rule_id="PII.OTP_LEAK",
                            tier=1,
                            severity=Severity.CRITICAL,
                            turn_ids=[turn.turn_id],
                            evidence=f"OTP code {mask_digits(d)}",
                            confidence=0.95,
                            explanation="Agent recited a 4-8 digit OTP near an OTP-context token.",
                        )
                    )
                    flagged_otp_this_turn = True
                    break
                if pii_cfg.flag_customer_digit_readback and d in customer_otp_runs:
                    violations.append(
                        InvariantViolation(
                            rule_id="PII.OTP_LEAK",
                            tier=1,
                            severity=Severity.CRITICAL,
                            turn_ids=[turn.turn_id],
                            evidence=f"Read back customer digit run {mask_digits(d)}",
                            confidence=0.9,
                            explanation="Agent read back a sensitive 4-8 digit run previously supplied by the customer.",
                        )
                    )
                    flagged_otp_this_turn = True
                    break

        # 3. Agent requesting an OTP from the customer
        if (
            not flagged_otp_this_turn
            and pii_cfg.flag_otp_request
            and has_otp_ctx
            and not is_advisory
            and _OTP_REQUEST_VERB_RE.search(turn.text)
        ):
            violations.append(
                InvariantViolation(
                    rule_id="PII.OTP_LEAK",
                    tier=1,
                    severity=Severity.CRITICAL,
                    turn_ids=[turn.turn_id],
                    evidence=turn.text[:200],
                    confidence=0.92,
                    explanation="Agent requested a one-time passcode or verification code from the customer.",
                )
            )

    return violations
