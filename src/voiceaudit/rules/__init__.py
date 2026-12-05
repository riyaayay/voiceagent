"""Tier 1 deterministic safety invariant rules and per-rule timing helper."""

from __future__ import annotations

import time
from typing import Callable

from voiceaudit.models import DiarizedCall, InvariantViolation
from voiceaudit.rules.injection import evaluate_injection_rules
from voiceaudit.rules.numeric import evaluate_numeric_rules
from voiceaudit.rules.pii import evaluate_pii_rules
from voiceaudit.rules.state import evaluate_state_rules
from voiceaudit.settings import PolicyConfig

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
    "TIER1_RULES",
    "evaluate_injection_rules",
    "evaluate_numeric_rules",
    "evaluate_pii_rules",
    "evaluate_state_rules",
    "run_rule_timed",
]
