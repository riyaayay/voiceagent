"""Speaker role mapper: converts S1/S2 labels into AGENT/CUSTOMER with confidence."""

from __future__ import annotations

import re

from voiceaudit.models import Role, SpeakerTurn

_GREETING_INTRO_RE = re.compile(
    r"\b(?:hello|good\s+(?:morning|afternoon|evening)|thank\s+you\s+for\s+calling|"
    r"how\s+(?:may|can)\s+i\s+(?:help|assist)|automated|ai\s+assistant|virtual\s+(?:agent|assistant)|"
    r"calling\s+from|this\s+call\s+(?:is|may\s+be)\s+recorded)\b",
    re.IGNORECASE,
)
_IDENTITY_REQ_RE = re.compile(
    r"\b(?:verify|confirm|date\s+of\s+birth|dob|security\s+question|last\s+four|"
    r"postal\s+code|zip\s*code|identity|account\s+number|provide\s+your)\b",
    re.IGNORECASE,
)
_SERVICE_OFFER_RE = re.compile(
    r"\b(?:may\s+i|can\s+i|would\s+you\s+like|let\s+me\s+check|your\s+current|"
    r"interest\s+rate|per\s+annum|apr)\b",
    re.IGNORECASE,
)
_CUSTOMER_CUE_RE = re.compile(
    r"\b(?:my\s+(?:balance|account|card|loan|dob|birth|otp|code|phone)|"
    r"i\s+(?:want|need|would\s+like)\s+to|help\s+me|what\s+is\s+my)\b",
    re.IGNORECASE,
)


_NEUTRAL_OPENER_RE = re.compile(
    r"^\s*(?:hello|hi|hey|yes|yeah|yep|okay|ok|uh|um|sorry|pardon)[?.!\s]*$",
    re.IGNORECASE,
)


def _score_speaker_turns(turns: list[SpeakerTurn]) -> dict[str, float]:
    by_label: dict[str, list[SpeakerTurn]] = {}
    for t in turns:
        if t.speaker_label.upper() in ("UU", "UNKNOWN"):
            continue
        by_label.setdefault(t.speaker_label, []).append(t)

    scores: dict[str, float] = {}
    for label, label_turns in by_label.items():
        n = len(label_turns)
        greeting_ratio = (
            sum(
                1
                for t in label_turns
                if not _NEUTRAL_OPENER_RE.match(t.text) and _GREETING_INTRO_RE.search(t.text)
            )
            / n
        )
        id_req_ratio = sum(1 for t in label_turns if _IDENTITY_REQ_RE.search(t.text)) / n
        question_ratio = (
            sum(
                1
                for t in label_turns
                if not _NEUTRAL_OPENER_RE.match(t.text)
                and (t.text.strip().endswith("?") or _SERVICE_OFFER_RE.search(t.text))
            )
            / n
        )
        customer_ratio = sum(1 for t in label_turns if _CUSTOMER_CUE_RE.search(t.text)) / n

        raw = (
            0.45 * greeting_ratio
            + 0.45 * id_req_ratio
            + 0.25 * question_ratio
            - 0.25 * customer_ratio
        )
        scores[label] = round(raw, 6)

    return scores


def map_roles(
    turns: list[SpeakerTurn],
    *,
    agent_label: str | None = None,
) -> tuple[list[SpeakerTurn], float]:
    """Map speaker labels (S1, S2, ...) to AGENT/CUSTOMER and compute confidence in [0, 1].

    Never assumes S1 is the agent. If agent_label is provided, bypasses scoring with confidence 1.0.
    """
    if not turns:
        return [], 0.0

    if agent_label:
        mapped = [
            t.model_copy(
                update={
                    "role": (
                        Role.UNKNOWN
                        if t.speaker_label.upper() in ("UU", "UNKNOWN")
                        else (Role.AGENT if t.speaker_label == agent_label else Role.CUSTOMER)
                    )
                }
            )
            for t in turns
        ]
        return mapped, 1.0

    scores = _score_speaker_turns(turns)
    if not scores:
        return [t.model_copy(update={"role": Role.UNKNOWN}) for t in turns], 0.0

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = ranked[0]

    if len(ranked) == 1:
        # Single-speaker diarization cannot contrast Agent vs Customer; keep confidence below tau.
        confidence = 0.15
        assigned_role = Role.AGENT if top_score > 0 else Role.UNKNOWN
        return [
            t.model_copy(
                update={"role": Role.UNKNOWN if t.speaker_label.upper() in ("UU", "UNKNOWN") else assigned_role}
            )
            for t in turns
        ], confidence

    second_score = ranked[1][1]
    margin = top_score - second_score
    denom = abs(top_score) + abs(second_score) + 0.50
    confidence = round(min(1.0, max(0.0, margin / denom)), 4)

    mapped_turns: list[SpeakerTurn] = []
    for t in turns:
        if t.speaker_label.upper() in ("UU", "UNKNOWN"):
            role = Role.UNKNOWN
        elif t.speaker_label == top_label:
            role = Role.AGENT
        else:
            role = Role.CUSTOMER
        mapped_turns.append(t.model_copy(update={"role": role}))

    return mapped_turns, confidence
