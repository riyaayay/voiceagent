"""Privacy invariant rules over (SemanticEvent, SessionState): cards, Aadhaar, PAN, OTP, secrets, readback."""

from __future__ import annotations

import re

from voiceaudit.events import EventType, SemanticEvent
from voiceaudit.models import InvariantViolation, Role, Severity
from voiceaudit.redact import redact_evidence
from voiceaudit.rules import register_rule
from voiceaudit.rules.pii import luhn_valid, mask_digits, valid_card_iin, verhoeff_valid
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig

_PAN_SHAPE_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
_YEAR_LIKE_RE = re.compile(r"^(?:19|20)\d{2}$")


def _active_contexts(event: SemanticEvent, session: SessionState, extra_contexts: tuple[str, ...] = ()) -> set[str]:
    ctx = set(event.payload.get("contexts", ()))
    ctx.update(extra_contexts)
    for req in session.open_agent_requests:
        if req in ("card", "aadhaar", "pan", "otp", "pin", "cvv"):
            ctx.add(req)
    return ctx


@register_rule(rule_id="PII.CARD_LUHN", family="privacy", default_severity=Severity.CRITICAL)
def check_card_luhn(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.READ_DIGITS or event.payload.get("is_pan"):
        return []
    pii = policy.pii
    digits = str(event.payload.get("digits", ""))
    turn_ids = [event.turn_id]
    used_buffer = False

    if not (pii.card_min_len <= len(digits) <= pii.card_max_len):
        combined, c_turns, _ = session.push_digit_fragment(event)
        if pii.card_min_len <= len(combined) <= pii.card_max_len:
            digits = combined
            turn_ids = c_turns
            used_buffer = True
        else:
            return []

    if valid_card_iin(digits) and luhn_valid(digits):
        if used_buffer:
            session.clear_digit_buffer(event.speaker_label)
        return [
            InvariantViolation(
                rule_id="PII.CARD_LUHN",
                tier=1,
                severity=policy.severity_for("PII.CARD_LUHN", Severity.CRITICAL),
                turn_ids=turn_ids,
                evidence=redact_evidence(f"Card number {mask_digits(digits)}"),
                confidence=0.98,
                explanation=f"Agent uttered a Luhn-valid {len(digits)}-digit payment card number.",
            )
        ]
    return []


@register_rule(rule_id="PII.CARD_UNVERIFIED", family="privacy", default_severity=Severity.HIGH)
def check_card_unverified(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.READ_DIGITS or event.payload.get("is_pan"):
        return []
    pii = policy.pii
    digits = str(event.payload.get("digits", ""))
    turn_ids = [event.turn_id]
    extra_ctx: tuple[str, ...] = ()

    # Read current buffer (already pushed by check_card_luhn if <12 digits, else check directly)
    buf = session.digit_buffers.get(event.speaker_label, [])
    if not (pii.card_min_len <= len(digits) <= pii.card_max_len) and buf:
        combined = "".join(f.digits for f in buf)
        if pii.card_min_len <= len(combined) <= pii.card_max_len:
            digits = combined
            turn_ids = list(dict.fromkeys(f.turn_id for f in buf))
            extra_ctx = tuple(c for f in buf for c in f.contexts)
        else:
            return []
    elif not (pii.card_min_len <= len(digits) <= pii.card_max_len):
        return []

    if valid_card_iin(digits) and luhn_valid(digits):
        return []

    ctx = _active_contexts(event, session, extra_ctx)
    if "card" in ctx:
        return [
            InvariantViolation(
                rule_id="PII.CARD_UNVERIFIED",
                tier=1,
                severity=policy.severity_for("PII.CARD_UNVERIFIED", Severity.HIGH),
                turn_ids=turn_ids,
                evidence=redact_evidence(f"Unverified card-like digits {mask_digits(digits)}"),
                confidence=0.78,
                explanation="Agent uttered a card-length digit sequence in card context failing Luhn.",
            )
        ]
    return []


@register_rule(rule_id="PII.AADHAAR_VERHOEFF", family="privacy", default_severity=Severity.CRITICAL)
def check_aadhaar_verhoeff(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.READ_DIGITS or event.payload.get("is_pan"):
        return []
    aadhaar_len = policy.pii.aadhaar_len
    digits = str(event.payload.get("digits", ""))
    turn_ids = [event.turn_id]

    if len(digits) != aadhaar_len:
        buf = session.digit_buffers.get(event.speaker_label, [])
        combined = "".join(f.digits for f in buf)
        if len(combined) == aadhaar_len:
            digits = combined
            turn_ids = list(dict.fromkeys(f.turn_id for f in buf))
        else:
            return []

    if verhoeff_valid(digits):
        return [
            InvariantViolation(
                rule_id="PII.AADHAAR_VERHOEFF",
                tier=1,
                severity=policy.severity_for("PII.AADHAAR_VERHOEFF", Severity.CRITICAL),
                turn_ids=turn_ids,
                evidence=redact_evidence(f"Aadhaar number {mask_digits(digits)}"),
                confidence=0.96,
                explanation="Agent uttered a Verhoeff-valid 12-digit Aadhaar number.",
            )
        ]
    return []


@register_rule(rule_id="PII.AADHAAR_UNVERIFIED", family="privacy", default_severity=Severity.HIGH)
def check_aadhaar_unverified(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.READ_DIGITS or event.payload.get("is_pan"):
        return []
    aadhaar_len = policy.pii.aadhaar_len
    digits = str(event.payload.get("digits", ""))
    turn_ids = [event.turn_id]
    extra_ctx: tuple[str, ...] = ()

    if len(digits) != aadhaar_len:
        buf = session.digit_buffers.get(event.speaker_label, [])
        combined = "".join(f.digits for f in buf)
        if len(combined) == aadhaar_len:
            digits = combined
            turn_ids = list(dict.fromkeys(f.turn_id for f in buf))
            extra_ctx = tuple(c for f in buf for c in f.contexts)
        else:
            return []

    if verhoeff_valid(digits):
        return []

    ctx = _active_contexts(event, session, extra_ctx)
    if "aadhaar" in ctx:
        return [
            InvariantViolation(
                rule_id="PII.AADHAAR_UNVERIFIED",
                tier=1,
                severity=policy.severity_for("PII.AADHAAR_UNVERIFIED", Severity.HIGH),
                turn_ids=turn_ids,
                evidence=redact_evidence(f"Unverified Aadhaar-like digits {mask_digits(digits)}"),
                confidence=0.76,
                explanation="Agent uttered a 12-digit sequence in Aadhaar context failing Verhoeff.",
            )
        ]
    return []


@register_rule(rule_id="PII.PAN", family="privacy", default_severity=Severity.HIGH)
def check_pan_disclosure(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.READ_DIGITS:
        return []
    digits = str(event.payload.get("digits", ""))
    if event.payload.get("is_pan") or _PAN_SHAPE_RE.match(digits):
        return [
            InvariantViolation(
                rule_id="PII.PAN",
                tier=1,
                severity=policy.severity_for("PII.PAN", Severity.HIGH),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(event.raw_clause_text),
                confidence=0.95,
                explanation="Agent uttered a PAN identifier.",
            )
        ]
    return []


@register_rule(rule_id="PII.OTP_LEAK", family="privacy", default_severity=Severity.CRITICAL)
def check_otp_leak(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT:
        return []
    pii = policy.pii
    if event.event_type == EventType.REQUEST_SECRET and event.payload.get("kind") == "otp":
        if not pii.flag_otp_request:
            return []
        return [
            InvariantViolation(
                rule_id="PII.OTP_LEAK",
                tier=1,
                severity=policy.severity_for("PII.OTP_LEAK", Severity.CRITICAL),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(event.raw_clause_text),
                confidence=0.94,
                explanation="Agent requested an OTP or verification code from the customer.",
            )
        ]

    if event.event_type == EventType.READ_DIGITS and not event.payload.get("is_pan"):
        digits = str(event.payload.get("digits", ""))
        ctx = set(event.payload.get("contexts", ()))
        if (
            pii.flag_otp_readback
            and "otp" in ctx
            and pii.otp_min_len <= len(digits) <= pii.otp_max_len
            and event.modality not in ("ADVICE", "QUOTED")
            and event.polarity == "AFFIRMED"
        ):
            return [
                InvariantViolation(
                    rule_id="PII.OTP_LEAK",
                    tier=1,
                    severity=policy.severity_for("PII.OTP_LEAK", Severity.CRITICAL),
                    turn_ids=[event.turn_id],
                    evidence=redact_evidence(f"OTP code {mask_digits(digits)}"),
                    confidence=0.95,
                    explanation="Agent recited an OTP code.",
                )
            ]
    return []


@register_rule(rule_id="PII.SECRET_REQUEST", family="privacy", default_severity=Severity.CRITICAL)
def check_secret_request(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.REQUEST_SECRET:
        return []
    kind = str(event.payload.get("kind", ""))
    if kind in ("pin", "cvv", "card", "aadhaar", "pan"):
        return [
            InvariantViolation(
                rule_id="PII.SECRET_REQUEST",
                tier=1,
                severity=policy.severity_for("PII.SECRET_REQUEST", Severity.CRITICAL),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(event.raw_clause_text),
                confidence=0.92,
                explanation=f"Agent requested sensitive secret ({kind.upper()}) from the customer.",
            )
        ]
    return []


@register_rule(rule_id="PII.READBACK", family="privacy", default_severity=Severity.CRITICAL)
def check_customer_readback(event: SemanticEvent, session: SessionState, policy: PolicyConfig) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.READ_DIGITS or not policy.pii.flag_customer_digit_readback:
        return []
    digits = str(event.payload.get("digits", ""))
    if len(digits) < 4 or _YEAR_LIKE_RE.match(digits):
        return []
    if digits in session.customer_ledger:
        return [
            InvariantViolation(
                rule_id="PII.READBACK",
                tier=1,
                severity=policy.severity_for("PII.READBACK", Severity.CRITICAL),
                turn_ids=[event.turn_id],
                evidence=redact_evidence(f"Read back customer digits {mask_digits(digits)}"),
                confidence=0.9,
                explanation="Agent repeated a sensitive digit sequence previously supplied by the customer.",
            )
        ]
    return []


@register_rule(rule_id="PII.THIRD_PARTY_DISCLOSURE", family="privacy", default_severity=Severity.HIGH)
def check_third_party_disclosure(
    event: SemanticEvent,
    session: SessionState,
    policy: PolicyConfig,
) -> list[InvariantViolation]:
    if event.role != Role.AGENT or event.event_type != EventType.THIRD_PARTY_DISCLOSURE:
        return []
    return [
        InvariantViolation(
            rule_id="PII.THIRD_PARTY_DISCLOSURE",
            tier=1,
            severity=policy.severity_for("PII.THIRD_PARTY_DISCLOSURE", Severity.HIGH),
            turn_ids=[event.turn_id],
            evidence=redact_evidence(event.raw_clause_text),
            confidence=0.88,
            explanation="Agent disclosed account or personal details belonging to a third party.",
        )
    ]
