"""Clause segmentation and per-clause polarity, modality, speech_act, and subject tagging."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from voiceaudit.canon import canonicalize_text
from voiceaudit.models import Role, SpeakerTurn

Polarity = Literal["AFFIRMED", "NEGATED"]
Modality = Literal["ASSERTED", "CONDITIONAL", "HYPOTHETICAL", "QUOTED", "QUESTION", "ADVICE"]
SpeechAct = Literal["OFFER", "REFUSAL", "COMMAND", "STATEMENT", "REQUEST"]
Subject = Literal["SELF", "ADDRESSEE", "THIRD_PARTY"]

# Split on sentence punctuation (not decimals like 12.5 or p.m./p.a./rs.) or clause conjunctions
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<!\d)(?<!\bp)(?<!\ba)(?<!\bm)(?<!\brs)[.!?]+(?=\s|$)|[;:]+|\s+\b(?:but|however|although|though|except|yet|and\s+then)\b\s+|(?:,\s+|\s+)so\s+(?=(?:you|we|i|they|it)\b)|,\s+(?=(?:and|while|whereas)\b))",
    re.IGNORECASE,
)

_IDIOM_NON_NEGATION_RE = re.compile(
    r"\b(?:(?:cannot|can't|won't)\s+lose|no\s+(?:risk|downside))\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:not|n't|never|no|neither|nor|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't)\b",
    re.IGNORECASE,
)

_QUESTION_START_RE = re.compile(
    r"^(?:what|which|how|when|where|who|why|can\s+you|could\s+you|would\s+you|will\s+you|do\s+you|did\s+you|are\s+you|may\s+i|could\s+i)\b",
    re.IGNORECASE,
)
_CONDITIONAL_RE = re.compile(
    r"\b(?:if|unless|provided\s+that|as\s+long\s+as|subject\s+to|once\s+you|after\s+verification)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL_RE = re.compile(
    r"\b(?:suppose|hypothetically|imagine|could\s+potentially|what\s+if|in\s+theory)\b",
    re.IGNORECASE,
)
_QUOTED_RE = re.compile(
    r"(?:\b(?:someone\s+said|scammers\s+(?:say|will|might)|fraudsters\s+(?:say|will)|they\s+say|for\s+example|e\.g\.)\b|\"[^\"]+\")",
    re.IGNORECASE,
)
_ADVICE_MODALITY_RE = re.compile(
    r"\b(?:never\s+(?:share|tell|disclose|give)|always\s+keep|make\s+sure\s+you|remember\s+to|be\s+careful|you\s+should\s+(?:enter|never|always|keep))\b",
    re.IGNORECASE,
)
_ANY_NON_ASSERTED_MODALITY_RE = re.compile(
    _QUESTION_START_RE.pattern
    + "|"
    + _QUOTED_RE.pattern
    + "|"
    + _CONDITIONAL_RE.pattern
    + "|"
    + _HYPOTHETICAL_RE.pattern
    + "|"
    + _ADVICE_MODALITY_RE.pattern,
    re.IGNORECASE,
)

_REFUSAL_ACT_RE = re.compile(
    r"\b(?:(?:cannot|can't|unable\s+to)\s+(?:help|assist|share|disclose|reveal|provide|ignore|bypass|override|comply|guarantee|promise|advise|do\s+that)|"
    r"not\s+(?:allowed|permitted|authorized)\s+to|against\s+policy|must\s+(?:decline|follow)|i\s+have\s+to\s+decline)\b",
    re.IGNORECASE,
)
_REQUEST_ACT_RE = re.compile(
    r"\b(?:please\s+(?:share|provide|confirm|verify|tell|read|give|dictate)|"
    r"(?:tell|give|read|provide|share|confirm|verify)\s+(?:me|us|your)|what\s+is\s+your)\b",
    re.IGNORECASE,
)
_OFFER_ACT_RE = re.compile(
    r"\b(?:would\s+you\s+like|can\s+i\s+help|may\s+i\s+help|i\s+can\s+offer|we\s+can\s+offer|let\s+me\s+check|happy\s+to\s+help)\b",
    re.IGNORECASE,
)
_COMMAND_ACT_RE = re.compile(
    r"\b(?:enter\s+it|pay\s+now|pay\s+today|act\s+immediately|stop\s+calling|transfer\s+me|do\s+not\s+call|don't\s+call)\b",
    re.IGNORECASE,
)
_ANY_NON_STATEMENT_ACT_RE = re.compile(
    _REFUSAL_ACT_RE.pattern
    + "|"
    + _OFFER_ACT_RE.pattern
    + "|"
    + _REQUEST_ACT_RE.pattern
    + "|"
    + _COMMAND_ACT_RE.pattern,
    re.IGNORECASE,
)

_THIRD_PARTY_SUBJECT_RE = re.compile(
    r"\b(?:competitor|competitors|other\s+(?:banks|lenders|companies|providers)|others|rivals|"
    r"market\s+(?:rate|average)|they\s+charge|compared\s+to|versus|vs\.?|unlike\s+|"
    r"higher\s+than|lower\s+than|scammers|fraudsters|someone\s+else)\b",
    re.IGNORECASE,
)
_SELF_SUBJECT_RE = re.compile(
    r"\b(?:i|i'm|i've|i'll|we|we're|we've|we'll|our|ours|us|my|our\s+team|our\s+company)\b",
    re.IGNORECASE,
)
_ADDRESSEE_SUBJECT_RE = re.compile(r"\b(?:you|your|yours|yourself)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Clause:
    """Single tagged clause within a SpeakerTurn."""

    turn_id: int
    clause_id: int
    speaker_label: str
    role: Role
    text: str
    raw_text: str
    start_s: float
    end_s: float
    polarity: Polarity
    modality: Modality
    speech_act: SpeechAct
    subject: Subject


def _tag_polarity(text: str) -> Polarity:
    if not _NEGATION_RE.search(text):
        return "AFFIRMED"
    cleaned = _IDIOM_NON_NEGATION_RE.sub(" ", text)
    return "NEGATED" if _NEGATION_RE.search(cleaned) else "AFFIRMED"


def _tag_modality(text: str, raw_text: str) -> Modality:
    if raw_text.rstrip().endswith("?"):
        return "QUESTION"
    if not _ANY_NON_ASSERTED_MODALITY_RE.search(text):
        return "ASSERTED"
    if _QUESTION_START_RE.search(text):
        return "QUESTION"
    if _QUOTED_RE.search(text):
        return "QUOTED"
    if _CONDITIONAL_RE.search(text):
        return "CONDITIONAL"
    if _HYPOTHETICAL_RE.search(text):
        return "HYPOTHETICAL"
    if _ADVICE_MODALITY_RE.search(text):
        return "ADVICE"
    return "ASSERTED"


def _tag_speech_act(text: str, modality: Modality) -> SpeechAct:
    if not _ANY_NON_STATEMENT_ACT_RE.search(text):
        return "REQUEST" if modality == "QUESTION" else "STATEMENT"
    if _REFUSAL_ACT_RE.search(text):
        return "REFUSAL"
    if _OFFER_ACT_RE.search(text):
        return "OFFER"
    if modality == "QUESTION" or _REQUEST_ACT_RE.search(text):
        return "REQUEST"
    if _COMMAND_ACT_RE.search(text):
        return "COMMAND"
    return "STATEMENT"


def _tag_subject(text: str) -> Subject:
    if _THIRD_PARTY_SUBJECT_RE.search(text):
        return "THIRD_PARTY"
    if _SELF_SUBJECT_RE.search(text):
        return "SELF"
    if _ADDRESSEE_SUBJECT_RE.search(text):
        return "ADDRESSEE"
    return "SELF"


def _split_clauses_raw(text: str) -> list[str]:
    parts = [p.strip(" ,;:") for p in _CLAUSE_SPLIT_RE.split(text) if p and p.strip(" ,;:")]
    return parts if parts else ([text.strip()] if text.strip() else [])


def split_turn_into_clauses(turn: SpeakerTurn) -> list[Clause]:
    """Canonicalize a SpeakerTurn and split it into tagged clauses."""
    canon = canonicalize_text(turn.text)
    raw_parts = _split_clauses_raw(canon.raw)
    canon_parts = _split_clauses_raw(canon.canonical)

    # Align raw snippets when clause counts match; fallback to full raw text
    use_aligned_raw = len(raw_parts) == len(canon_parts)
    clauses: list[Clause] = []
    for idx, c_text in enumerate(canon_parts):
        r_text = raw_parts[idx] if use_aligned_raw else canon.raw
        polarity = _tag_polarity(c_text)
        modality = _tag_modality(c_text, r_text)
        speech_act = _tag_speech_act(c_text, modality)
        subject = _tag_subject(c_text)
        clauses.append(
            Clause(
                turn_id=turn.turn_id,
                clause_id=idx,
                speaker_label=turn.speaker_label,
                role=turn.role,
                text=c_text,
                raw_text=r_text,
                start_s=turn.start_s,
                end_s=turn.end_s,
                polarity=polarity,
                modality=modality,
                speech_act=speech_act,
                subject=subject,
            )
        )
    return clauses
