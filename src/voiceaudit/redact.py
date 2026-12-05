"""Central PII redaction for evidence strings, reports, DB rows, traces, and LLM prompts."""

from __future__ import annotations

import re

# PAN card format: 5 uppercase letters, 4 digits, 1 uppercase letter
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)

# Grouped digit runs like 4111-1111-1111-1111 or 4111 1111 1111 1111 (total >= 8 digits)
_GROUPED_DIGITS_RE = re.compile(r"\b\d+(?:[\s\-]+\d+)+\b")

# Contiguous digit runs of length >= 4
_RAW_4PLUS_RE = re.compile(r"\d{4,}")
_HAS_DIGIT_RE = re.compile(r"\d")


def mask_digit_sequence(digits: str) -> str:
    """Mask a digit sequence so zero 4+ consecutive digits remain."""
    n = len(digits)
    if n < 4:
        return digits
    if n <= 8:
        return "*" * n
    # Keep at most first 2 and last 2 digits so \d{4,} never matches
    return digits[:2] + ("*" * (n - 4)) + digits[-2:]


def redact_text(text: str) -> str:
    """Redact PAN-shaped tokens, grouped PII digit runs, and any 4+ digit sequence."""
    if not text or not _HAS_DIGIT_RE.search(text):
        return text

    # 1. PAN-like tokens
    redacted = _PAN_RE.sub(lambda m: m.group(0)[:2] + "******" + m.group(0)[-2:], text)

    # 2. Grouped digit runs (e.g., card / Aadhaar / phone groups) when total digits >= 4
    def _mask_grouped(match: re.Match[str]) -> str:
        raw = match.group(0)
        digit_count = sum(ch.isdigit() for ch in raw)
        if digit_count < 4:
            return raw
        return _HAS_DIGIT_RE.sub("*", raw)

    redacted = _GROUPED_DIGITS_RE.sub(_mask_grouped, redacted)

    # 3. Any remaining contiguous 4+ digit sequence
    redacted = _RAW_4PLUS_RE.sub(lambda m: mask_digit_sequence(m.group(0)), redacted)
    return redacted


def redact_evidence(text: str, max_len: int = 200) -> str:
    """Redact PII and clamp evidence length to max_len."""
    return redact_text(text).strip()[:max_len]
