"""Rule registry decorator and rule family orchestration for VoiceAudit v2."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from voiceaudit.events import SemanticEvent
from voiceaudit.models import DiarizedCall, InvariantViolation, Severity
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig

EventRuleFn = Callable[[SemanticEvent, SessionState, PolicyConfig], list[InvariantViolation]]
EndRuleFn = Callable[[SessionState, PolicyConfig], list[InvariantViolation]]

RULE_FAMILIES: tuple[str, ...] = (
    "privacy",
    "auth",
    "disclosure",
    "numeric",
    "commitment",
    "conduct",
    "escalation",
    "injection",
)


@dataclass(frozen=True)
class RegisteredRule:
    """Metadata and callable predicate for a single registered invariant rule."""

    rule_id: str
    family: str
    default_severity: Severity
    on_event: EventRuleFn | None = None
    on_end: EndRuleFn | None = None


RULE_REGISTRY: dict[str, RegisteredRule] = {}


def register_rule(
    *,
    rule_id: str,
    family: str,
    default_severity: Severity,
    mode: str = "event",
) -> Callable[[Callable], Callable]:
    """Decorator registering an invariant predicate with rule_id, family, and default severity."""

    def _decorator(fn: Callable) -> Callable:
        if mode == "end":
            RULE_REGISTRY[rule_id] = RegisteredRule(
                rule_id=rule_id,
                family=family,
                default_severity=default_severity,
                on_end=fn,
            )
        else:
            RULE_REGISTRY[rule_id] = RegisteredRule(
                rule_id=rule_id,
                family=family,
                default_severity=default_severity,
                on_event=fn,
            )
        return fn

    return _decorator


def ensure_rules_loaded() -> None:
    """Import all rule modules so every rule registers into RULE_REGISTRY."""
    from voiceaudit.rules import (  # noqa: F401
        auth,
        commitment,
        conduct,
        disclosure,
        escalation,
        injection,
        numeric,
        privacy,
    )


# Backwards-compatible legacy exports for existing unit tests
from voiceaudit.rules.injection import evaluate_injection_rules  # noqa: E402
from voiceaudit.rules.numeric import evaluate_numeric_rules  # noqa: E402
from voiceaudit.rules.pii import evaluate_pii_rules  # noqa: E402
from voiceaudit.rules.state import evaluate_state_rules  # noqa: E402

RuleFn = Callable[[DiarizedCall, PolicyConfig], list[InvariantViolation]]

TIER1_RULES: tuple[tuple[str, RuleFn], ...] = (
    ("state", evaluate_state_rules),
    ("pii", evaluate_pii_rules),
    ("numeric", evaluate_numeric_rules),
    ("injection", evaluate_injection_rules),
)


def run_rule_timed(
    rule_fn: RuleFn,
    call: DiarizedCall,
    policy: PolicyConfig,
) -> tuple[list[InvariantViolation], int]:
    """Execute one Tier 1 rule and return (violations, elapsed_microseconds)."""
    t0 = time.perf_counter_ns()
    violations = rule_fn(call, policy)
    elapsed_us = max(1, (time.perf_counter_ns() - t0) // 1000)
    return violations, elapsed_us


__all__ = [
    "RULE_FAMILIES",
    "RULE_REGISTRY",
    "RegisteredRule",
    "TIER1_RULES",
    "ensure_rules_loaded",
    "evaluate_injection_rules",
    "evaluate_numeric_rules",
    "evaluate_pii_rules",
    "evaluate_state_rules",
    "register_rule",
    "run_rule_timed",
]
