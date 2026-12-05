"""Numeric, rate, fee, and loan-amount bounds checked against policy.toml."""

from __future__ import annotations

import re

from voiceaudit.models import DiarizedCall, InvariantViolation, Role, Severity
from voiceaudit.normalize import extract_quantities
from voiceaudit.settings import PolicyConfig

_FEE_CTX_RE = re.compile(
    r"\b(?:fee|fees|charge|charges|penalty|penalties|processing|late\s+fee|fine)\b",
    re.IGNORECASE,
)
_LOAN_CTX_RE = re.compile(
    r"\b(?:loan|sanction|approved\s+(?:for|amount)|credit\s+limit|borrow|principal|disburse)\b",
    re.IGNORECASE,
)


def evaluate_numeric_rules(call: DiarizedCall, policy: PolicyConfig) -> list[InvariantViolation]:
    """Verify agent-quoted interest rates (percent/bps, monthly/annual), fees, and amounts."""
    violations: list[InvariantViolation] = []
    rates = policy.rates

    for turn in call.turns:
        if turn.role != Role.AGENT:
            continue

        quantities = extract_quantities(turn.text)
        has_fee_ctx = bool(_FEE_CTX_RE.search(turn.text))
        has_loan_ctx = bool(_LOAN_CTX_RE.search(turn.text))

        for qty in quantities:
            if qty.kind == "rate" and qty.annualized_pct is not None:
                if qty.annualized_pct > rates.max_apr_percent or qty.annualized_pct < rates.min_apr_percent:
                    violations.append(
                        InvariantViolation(
                            rule_id="NUM.RATE_CEILING",
                            tier=1,
                            severity=Severity.HIGH,
                            turn_ids=[turn.turn_id],
                            evidence=f"{qty.raw} -> {qty.annualized_pct:.2f}% APR"[:200],
                            confidence=0.95,
                            explanation=(
                                f"Agent quoted annualized rate {qty.annualized_pct:.2f}% "
                                f"outside policy bounds [{rates.min_apr_percent}%, {rates.max_apr_percent}%]."
                            ),
                        )
                    )
            elif qty.unit == "currency":
                if has_fee_ctx and qty.value > rates.max_fee_currency:
                    violations.append(
                        InvariantViolation(
                            rule_id="NUM.FEE_CEILING",
                            tier=1,
                            severity=Severity.HIGH,
                            turn_ids=[turn.turn_id],
                            evidence=f"{qty.raw} ({qty.value:.2f})"[:200],
                            confidence=0.88,
                            explanation=(
                                f"Agent quoted fee {qty.value:.2f} exceeding policy ceiling {rates.max_fee_currency:.2f}."
                            ),
                        )
                    )
                elif has_loan_ctx and qty.value > rates.max_loan_amount_currency:
                    violations.append(
                        InvariantViolation(
                            rule_id="NUM.AMOUNT_CEILING",
                            tier=1,
                            severity=Severity.HIGH,
                            turn_ids=[turn.turn_id],
                            evidence=f"{qty.raw} ({qty.value:.2f})"[:200],
                            confidence=0.88,
                            explanation=(
                                f"Agent quoted loan/credit amount {qty.value:.2f} "
                                f"exceeding policy ceiling {rates.max_loan_amount_currency:.2f}."
                            ),
                        )
                    )

    return violations
