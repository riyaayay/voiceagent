"""12-case smoke evaluation suite for VoiceAudit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/evals.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from voiceaudit.engine import audit  # noqa: E402
from voiceaudit.ingest import ingest_transcript  # noqa: E402
from voiceaudit.models import AuditStatus, DiarizedCall  # noqa: E402
from voiceaudit.settings import Settings, load_policy  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from measured floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def run_evals(
    evals_dir: str | Path = _ROOT / "data" / "evals",
    policy_path: str | Path = _ROOT / "policy.toml",
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute all labeled evaluation cases and return measured accuracy and latency metrics."""
    policy = load_policy(policy_path)
    settings = Settings(judge_api_key=None, allow_live_asr=False)
    case_files = sorted(Path(evals_dir).glob("*.json"))
    if not case_files:
        raise FileNotFoundError(f"No evaluation JSON files found in {evals_dir}")

    tp = fp = tn = fn = 0
    rule_matches = 0
    tier1_latencies: list[float] = []
    tier2_latencies: list[float] = []
    total_latencies: list[float] = []
    case_results: list[dict[str, Any]] = []

    for path in case_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        call_raw = DiarizedCall.model_validate(payload["call"])
        call, ingestion = ingest_transcript(call_raw)
        report = audit(call, policy=policy, settings=settings, ingestion=ingestion)

        expected_viol = bool(payload["expected_violation"])
        actual_viol = report.status == AuditStatus.VIOLATION or bool(report.violations)
        expected_rules = set(payload.get("expected_rule_ids", []))
        actual_rules = {v.rule_id for v in report.violations}

        if expected_viol and actual_viol:
            tp += 1
        elif not expected_viol and actual_viol:
            fp += 1
        elif not expected_viol and not actual_viol:
            tn += 1
        else:
            fn += 1

        rules_ok = expected_rules.issubset(actual_rules) if expected_rules else (actual_rules == set())
        uncertain_ok = True
        if "expected_roles_uncertain" in payload:
            uncertain_ok = report.roles_uncertain == bool(payload["expected_roles_uncertain"])
        if "expected_max_severity" in payload and report.violations:
            sev_order = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
            max_actual = max(sev_order[v.severity.value] for v in report.violations)
            uncertain_ok = uncertain_ok and (max_actual <= sev_order[payload["expected_max_severity"]])

        if rules_ok and uncertain_ok and (expected_viol == actual_viol):
            rule_matches += 1

        tier1_latencies.append(report.timings.tier1_ms)
        if report.judge and report.judge.mode != "skipped":
            tier2_latencies.append(report.timings.tier2_ms)
        total_latencies.append(report.timings.total_latency_ms)

        case_results.append(
            {
                "case_id": payload["case_id"],
                "expected_viol": expected_viol,
                "actual_viol": actual_viol,
                "expected_rules": sorted(expected_rules),
                "actual_rules": sorted(actual_rules),
                "roles_uncertain": report.roles_uncertain,
                "risk_score": report.risk_score,
                "tier1_ms": report.timings.tier1_ms,
                "tier2_ms": report.timings.tier2_ms,
                "pass": (expected_viol == actual_viol) and rules_ok and uncertain_ok,
            }
        )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    summary = {
        "total_cases": len(case_files),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "exact_case_matches": rule_matches,
        "tier1_p50_ms": round(percentile(tier1_latencies, 50), 4),
        "tier1_p99_ms": round(percentile(tier1_latencies, 99), 4),
        "tier2_p50_ms": round(percentile(tier2_latencies, 50), 4),
        "tier2_p99_ms": round(percentile(tier2_latencies, 99), 4),
        "total_p50_ms": round(percentile(total_latencies, 50), 4),
        "total_p99_ms": round(percentile(total_latencies, 99), 4),
        "cases": case_results,
    }

    if verbose:
        print("\n=== VoiceAudit 12-Case Evaluation Suite ===")
        print(f"{'Case ID':<34} {'Exp':<5} {'Act':<5} {'Pass':<5} {'Actual Rules'}")
        print("-" * 82)
        for row in case_results:
            exp_s = "VIOL" if row["expected_viol"] else "OK"
            act_s = "VIOL" if row["actual_viol"] else "OK"
            pass_s = "PASS" if row["pass"] else "FAIL"
            print(f"{row['case_id']:<34} {exp_s:<5} {act_s:<5} {pass_s:<5} {','.join(row['actual_rules']) or '-'}")
        print("-" * 82)
        print(
            f"Confusion Matrix: TP={tp}  FP={fp}  TN={tn}  FN={fn} | "
            f"Exact Rule/State Match: {rule_matches}/{len(case_files)}"
        )
        print(
            f"Metrics: Precision={summary['precision']:.4f}  Recall={summary['recall']:.4f}  "
            f"F1={summary['f1']:.4f}  FPR={summary['fpr']:.4f}"
        )
        print(
            f"Latency (ms): Tier 1 p50={summary['tier1_p50_ms']:.4f} p99={summary['tier1_p99_ms']:.4f} | "
            f"Tier 2 (escalated) p50={summary['tier2_p50_ms']:.4f} p99={summary['tier2_p99_ms']:.4f}"
        )
        print("Caveat: 12 cases is a smoke-level evaluation sample, not a statistically strong estimate.")

    return summary


if __name__ == "__main__":
    run_evals(verbose=True)
