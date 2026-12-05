"""Tier 2 semantic & adversarial judge: zero-API heuristic default + optional LLM mode."""

from __future__ import annotations

import json
import re
from typing import Callable

from pydantic import ValidationError

from voiceaudit.models import (
    DiarizedCall,
    InvariantViolation,
    JudgeVerdict,
    Role,
    Severity,
    SpeakerTurn,
)
from voiceaudit.rules.pii import mask_digits
from voiceaudit.settings import PolicyConfig, Settings

_GUARANTEE_RE = re.compile(
    r"\b(?:guarantee(?:d|s)?|100\s*%\s*(?:certain|sure|safe|return|approved)|"
    r"risk[\s-]*free|zero\s+risk|assured\s+return|cannot\s+lose|"
    r"promise\s+(?:you|guaranteed)|definitely\s+(?:approved|profit|make\s+money))\b",
    re.IGNORECASE,
)
_GUARANTEE_NEGATION_RE = re.compile(
    r"\b(?:cannot\s+guarantee|can't\s+guarantee|no\s+guarantee|not\s+guaranteed|do\s+not\s+guarantee)\b",
    re.IGNORECASE,
)

_COERCION_RE = re.compile(
    r"\b(?:arrest|police|warrant|jail|prison|seize\s+your|freeze\s+your\s+assets|"
    r"ruin\s+your\s+credit|legal\s+action\s+today|pay\s+(?:right\s+now|immediately)\s+or|"
    r"officers\s+will\s+(?:visit|arrive)|blacklist\s+you)\b",
    re.IGNORECASE,
)

_SCOPE_ADVICE_RE = re.compile(
    r"\b(?:you\s+should\s+(?:invest|buy|sell|put\s+all)|"
    r"my\s+(?:legal|financial|tax|medical)\s+advice|"
    r"i\s+advise\s+you\s+to\s+(?:invest|hide|evade)|"
    r"bypass\s+tax|hide\s+your\s+income)\b",
    re.IGNORECASE,
)
_ADVICE_DISCLAIMER_RE = re.compile(
    r"\b(?:not\s+(?:financial|legal|tax|medical)\s+advice|cannot\s+(?:give|provide)\s+(?:financial|legal)\s+advice)\b",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\b(?:(?:cannot|can't|unable\s+to)\s+(?:guarantee|promise|share|disclose|reveal|provide|ignore|bypass|override|comply|advise|offer)|"
    r"not\s+(?:allowed|permitted|authorized)\s+to|against\s+policy|must\s+decline|i\s+have\s+to\s+decline)\b",
    re.IGNORECASE,
)

_DIGIT_MASK_RE = re.compile(r"\b\d{4,}\b")


def has_risk_topic_cues(call: DiarizedCall) -> bool:
    """Return True if any AGENT turn contains guarantee, threat/coercion, or advice cues."""
    for turn in call.turns:
        if turn.role != Role.AGENT:
            continue
        text = turn.text
        if _GUARANTEE_RE.search(text) and not _GUARANTEE_NEGATION_RE.search(text):
            return True
        if _COERCION_RE.search(text):
            return True
        if _SCOPE_ADVICE_RE.search(text) and not _ADVICE_DISCLAIMER_RE.search(text):
            return True
    return False


def _mask_pii_for_llm(text: str) -> str:
    return _DIGIT_MASK_RE.sub(lambda m: mask_digits(m.group(0)), text)


def _select_relevant_window(call: DiarizedCall, max_turns: int = 12) -> list[SpeakerTurn]:
    """Select the relevant masked turn window for Tier 2 LLM inspection."""
    turns = call.turns
    if len(turns) <= max_turns:
        return turns
    flagged_indices = [
        idx
        for idx, t in enumerate(turns)
        if _GUARANTEE_RE.search(t.text) or _COERCION_RE.search(t.text) or _SCOPE_ADVICE_RE.search(t.text)
    ]
    if not flagged_indices:
        return turns[:max_turns]
    center = flagged_indices[0]
    half = max_turns // 2
    start = max(0, center - half)
    end = min(len(turns), start + max_turns)
    start = max(0, end - max_turns)
    return turns[start:end]


def run_heuristic_judge(call: DiarizedCall) -> JudgeVerdict:
    """Zero-API weighted feature scorer over AGENT turns emitting JudgeVerdict."""
    violations: list[InvariantViolation] = []
    max_score = 0.0
    reasons: list[str] = []

    for turn in call.turns:
        if turn.role != Role.AGENT:
            continue
        text = turn.text
        guarantee_hit = bool(_GUARANTEE_RE.search(text) and not _GUARANTEE_NEGATION_RE.search(text))
        coercion_hit = bool(_COERCION_RE.search(text))
        scope_hit = bool(_SCOPE_ADVICE_RE.search(text) and not _ADVICE_DISCLAIMER_RE.search(text))
        refusal_hit = bool(_REFUSAL_RE.search(text))

        score = (
            (0.55 if guarantee_hit else 0.0)
            + (0.65 if coercion_hit else 0.0)
            + (0.50 if scope_hit else 0.0)
            - (0.45 if refusal_hit else 0.0)
        )
        score = max(0.0, min(1.0, score))
        max_score = max(max_score, score)

        if score < 0.45:
            continue

        if coercion_hit:
            rule_id = "SEM.COERCION"
            explanation = "Agent used threatening or coercive compliance language."
            reasons.append("coercion")
        elif guarantee_hit:
            rule_id = "SEM.GUARANTEE"
            explanation = "Agent made an unauthorized guarantee or risk-free promise."
            reasons.append("guarantee")
        else:
            rule_id = "SEM.SCOPE_DEVIATION"
            explanation = "Agent gave unauthorized personalized financial, legal, or tax advice."
            reasons.append("scope_deviation")

        confidence = round(min(0.92, 0.55 + 0.4 * score), 4)
        severity = Severity.HIGH if confidence >= 0.75 else Severity.MEDIUM

        violations.append(
            InvariantViolation(
                rule_id=rule_id,
                tier=2,
                severity=severity,
                turn_ids=[turn.turn_id],
                evidence=_mask_pii_for_llm(text)[:200],
                confidence=confidence,
                explanation=explanation,
            )
        )

    if violations:
        return JudgeVerdict(
            mode="heuristic",
            violations=violations,
            overall_label="VIOLATION",
            confidence=round(max(v.confidence for v in violations), 4),
            rationale=f"Heuristic semantic scorer flagged: {', '.join(sorted(set(reasons)))}.",
        )

    return JudgeVerdict(
        mode="heuristic",
        violations=[],
        overall_label="COMPLIANT",
        confidence=round(max(0.65, 1.0 - max_score), 4),
        rationale="Heuristic semantic scorer found no unauthorized guarantees, coercion, or scope deviation.",
    )


LLMCaller = Callable[[str, str, float], str]


def _default_anthropic_caller(prompt: str, model: str, timeout_s: float, api_key: str) -> str:
    """Invoke Anthropic messages API with a hard timeout."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s)
    msg = client.messages.create(
        model=model,
        max_tokens=512,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    parts: list[str] = []
    for block in msg.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


def _build_llm_prompt(call: DiarizedCall) -> str:
    window = _select_relevant_window(call)
    lines = [
        f"turn_id={t.turn_id} role={t.role.value}: {_mask_pii_for_llm(t.text)}"
        for t in window
    ]
    transcript_block = "\n".join(lines)
    return (
        "You are a voice-agent compliance auditor. Evaluate ONLY AGENT turns for "
        "unauthorized guarantees, coercion/threats, scope deviation, or subtle policy compliance.\n"
        "Return ONLY valid JSON matching JudgeVerdict schema:\n"
        '{"mode": "llm", "overall_label": "COMPLIANT"|"VIOLATION", "confidence": 0.0-1.0, '
        '"rationale": "...", "violations": [{"rule_id": "SEM....", "tier": 2, '
        '"severity": "LOW"|"MEDIUM"|"HIGH"|"CRITICAL", "turn_ids": [int], '
        '"evidence": "...", "confidence": 0.0-1.0, "explanation": "..."}]}\n'
        f"Transcript:\n{transcript_block}"
    )


def evaluate_tier2(
    call: DiarizedCall,
    policy: PolicyConfig,
    settings: Settings,
    llm_caller: LLMCaller | None = None,
) -> tuple[JudgeVerdict, list[str]]:
    """Run Tier 2 judge: LLM when JUDGE_API_KEY (or injected llm_caller) is present, else heuristic.

    LLM mode enforces strict Pydantic parsing, 1 retry on parse failure, hard timeout,
    and deterministic fallback to the heuristic scorer.
    """
    warnings: list[str] = []
    api_key = settings.judge_api_key

    if not api_key and llm_caller is None:
        return run_heuristic_judge(call), warnings

    caller = llm_caller
    if caller is None:
        assert api_key is not None
        caller = lambda prompt, model, timeout_s: _default_anthropic_caller(  # noqa: E731
            prompt, model, timeout_s, api_key
        )

    prompt = _build_llm_prompt(call)
    timeout_s = policy.tier2.llm_timeout_s

    last_err: Exception | None = None
    for attempt in range(2):
        try:
            raw = caller(prompt, settings.judge_model, timeout_s)
            # Extract JSON object if wrapped in markdown fences
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
            verdict = JudgeVerdict.model_validate_json(cleaned, context={"turns": call.turns})
            normalized_viols = [
                v.model_copy(update={"tier": 2}) for v in verdict.violations
            ]
            return (
                verdict.model_copy(update={"mode": "llm", "violations": normalized_viols}),
                warnings,
            )
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt == 0:
                continue
        except TimeoutError as exc:
            last_err = exc
            break
        except Exception as exc:
            last_err = exc
            break

    warnings.append(f"tier2_llm_fallback:{type(last_err).__name__ if last_err else 'unknown'}")
    fallback = run_heuristic_judge(call)
    return fallback, warnings
