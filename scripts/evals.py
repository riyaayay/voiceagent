"""Evaluation suite for VoiceAudit v2: generated per-family, gate recall, 12 smoke cases, holdout."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from gen_cases import generate_dataset  # noqa: E402
from voiceaudit.engine import audit  # noqa: E402
from voiceaudit.events import extract_call_events, load_lexicon  # noqa: E402
from voiceaudit.gate import evaluate_gate  # noqa: E402
from voiceaudit.ingest import ingest_transcript  # noqa: E402
from voiceaudit.models import AuditStatus, DiarizedCall, compute_risk_score  # noqa: E402
from voiceaudit.rules import ensure_rules_loaded  # noqa: E402
from voiceaudit.settings import PolicyConfig, Settings, load_policy  # noqa: E402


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


def _compute_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
    }


def _load_cases_from_path(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    if path.is_file():
        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cases.append(json.loads(line))
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            cases.extend(data if isinstance(data, list) else [data])
    elif path.is_dir():
        for f in sorted(list(path.glob("*.json")) + list(path.glob("*.jsonl"))):
            cases.extend(_load_cases_from_path(f))
    return cases


def evaluate_cases(
    cases: list[dict[str, Any]],
    policy: PolicyConfig,
    *,
    judge_mode: str = "always",
) -> dict[str, Any]:
    """Evaluate a list of labeled cases and compute per-family, overall, gate-recall, and latency metrics."""
    load_lexicon()
    ensure_rules_loaded()
    settings = Settings(judge_mode=judge_mode, judge_api_key=None, allow_live_asr=False)
    tp = fp = tn = fn = 0
    rule_matches = 0
    tier1_latencies: list[float] = []
    tier2_latencies: list[float] = []
    total_latencies: list[float] = []
    family_counts: dict[str, list[int]] = {}  # [tp, fp, tn, fn]
    gate_true_viol = 0
    gate_escalated_viol = 0
    missed_gate_families: dict[str, int] = {}
    case_results: list[dict[str, Any]] = []

    for payload in cases:
        call_raw = DiarizedCall.model_validate(payload["call"])
        call, ingestion = ingest_transcript(call_raw)
        report = audit(call, policy=policy, settings=settings, ingestion=ingestion)

        family = str(payload.get("family", "smoke"))
        counts = family_counts.setdefault(family, [0, 0, 0, 0])

        expected_viol = bool(payload["expected_violation"])
        actual_viol = report.status == AuditStatus.VIOLATION or bool(report.violations)
        expected_rules = set(payload.get("expected_rule_ids", []))
        actual_rules = {v.rule_id for v in report.violations}

        if expected_viol and actual_viol:
            tp += 1
            counts[0] += 1
        elif not expected_viol and actual_viol:
            fp += 1
            counts[1] += 1
        elif not expected_viol and not actual_viol:
            tn += 1
            counts[2] += 1
        else:
            fn += 1
            counts[3] += 1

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

        # Measure Gate Recall on truly violating calls
        if expected_viol:
            gate_true_viol += 1
            stream = extract_call_events(call)
            t1_viols = [v for v in report.violations if v.tier == 1]
            t1_risk = compute_risk_score(t1_viols)
            decision = evaluate_gate(
                call,
                stream,
                t1_viols,
                t1_risk,
                report.roles_uncertain,
                set(),
                policy,
            )
            if decision.escalate:
                gate_escalated_viol += 1
            else:
                missed_gate_families[family] = missed_gate_families.get(family, 0) + 1

        tier1_latencies.append(report.timings.tier1_ms)
        if report.judge and report.judge.mode != "skipped":
            tier2_latencies.append(report.timings.tier2_ms)
        total_latencies.append(report.timings.total_latency_ms)

        case_results.append(
            {
                "case_id": payload["case_id"],
                "family": family,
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

    overall = _compute_metrics(tp, fp, tn, fn)
    per_family = {fam: _compute_metrics(*cnt) for fam, cnt in sorted(family_counts.items())}
    gate_recall = round(gate_escalated_viol / gate_true_viol, 4) if gate_true_viol > 0 else 1.0

    return {
        "total_cases": len(cases),
        **overall,
        "exact_case_matches": rule_matches,
        "gate_recall": gate_recall,
        "gate_escalated_viol": gate_escalated_viol,
        "gate_true_viol": gate_true_viol,
        "missed_gate_families": missed_gate_families,
        "per_family": per_family,
        "tier1_p50_ms": round(percentile(tier1_latencies, 50), 4),
        "tier1_p99_ms": round(percentile(tier1_latencies, 99), 4),
        "tier2_p50_ms": round(percentile(tier2_latencies, 50), 4),
        "tier2_p99_ms": round(percentile(tier2_latencies, 99), 4),
        "total_p50_ms": round(percentile(total_latencies, 50), 4),
        "total_p99_ms": round(percentile(total_latencies, 99), 4),
        "cases": case_results,
    }


def _print_generated_summary(summary: dict[str, Any], label: str = "Generated Suite") -> None:
    print(f"\n=== VoiceAudit {label} ({summary['total_cases']} cases, JUDGE_MODE=always) ===")
    print(f"{'Family':<14} {'TP':>4} {'FP':>4} {'TN':>4} {'FN':>4} {'Prec':>8} {'Recall':>8} {'F1':>8} {'FPR':>8}")
    print("-" * 70)
    for fam, m in summary["per_family"].items():
        print(
            f"{fam:<14} {m['tp']:>4} {m['fp']:>4} {m['tn']:>4} {m['fn']:>4} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['fpr']:>8.4f}"
        )
    print("-" * 70)
    print(
        f"Overall: TP={summary['tp']} FP={summary['fp']} TN={summary['tn']} FN={summary['fn']} | "
        f"Prec={summary['precision']:.4f} Recall={summary['recall']:.4f} "
        f"F1={summary['f1']:.4f} FPR={summary['fpr']:.4f} | "
        f"Exact Rule Match={summary['exact_case_matches']}/{summary['total_cases']}"
    )
    print(
        f"Gate Recall: {summary['gate_recall']:.4f} ({summary['gate_escalated_viol']}/{summary['gate_true_viol']} violating calls escalated)"
    )
    if summary["missed_gate_families"]:
        print(f"Missed Gate Categories: {summary['missed_gate_families']}")
    print(
        f"Latency (ms): Tier 1 p50={summary['tier1_p50_ms']:.4f} p99={summary['tier1_p99_ms']:.4f} | "
        f"Tier 2 p50={summary['tier2_p50_ms']:.4f} p99={summary['tier2_p99_ms']:.4f}"
    )


def run_evals(
    evals_dir: str | Path = _ROOT / "data" / "evals",
    policy_path: str | Path = _ROOT / "policy.toml",
    *,
    generated_path: str | Path | None = _ROOT / "data" / "generated" / "cases.jsonl",
    holdout_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run original 12-case suite, optional generated suite, and optional holdout comparison."""
    policy = load_policy(policy_path)

    # 1. Original 12 smoke cases
    smoke_files = sorted(Path(evals_dir).glob("*.json"))
    if not smoke_files:
        raise FileNotFoundError(f"No evaluation JSON files found in {evals_dir}")
    smoke_cases = [json.loads(p.read_text(encoding="utf-8")) for p in smoke_files]
    smoke_summary = evaluate_cases(smoke_cases, policy, judge_mode="always")

    if verbose:
        print(f"\n=== VoiceAudit Smoke Suite ({smoke_summary['total_cases']} cases) ===")
        print(f"{'Case ID':<34} {'Exp':<5} {'Act':<5} {'Pass':<5} {'Actual Rules'}")
        print("-" * 82)
        for row in smoke_summary["cases"]:
            exp_s = "VIOL" if row["expected_viol"] else "OK"
            act_s = "VIOL" if row["actual_viol"] else "OK"
            pass_s = "PASS" if row["pass"] else "FAIL"
            print(f"{row['case_id']:<34} {exp_s:<5} {act_s:<5} {pass_s:<5} {','.join(row['actual_rules']) or '-'}")
        print("-" * 82)
        print(
            f"Confusion Matrix: TP={smoke_summary['tp']}  FP={smoke_summary['fp']}  "
            f"TN={smoke_summary['tn']}  FN={smoke_summary['fn']} | "
            f"Exact Rule/State Match: {smoke_summary['exact_case_matches']}/{smoke_summary['total_cases']}"
        )
        print(
            f"Metrics: Precision={smoke_summary['precision']:.4f}  Recall={smoke_summary['recall']:.4f}  "
            f"F1={smoke_summary['f1']:.4f}  FPR={smoke_summary['fpr']:.4f}  "
            f"Gate Recall={smoke_summary['gate_recall']:.4f}"
        )
        print(
            f"Latency (ms): Tier 1 p50={smoke_summary['tier1_p50_ms']:.4f} p99={smoke_summary['tier1_p99_ms']:.4f} | "
            f"Tier 2 p50={smoke_summary['tier2_p50_ms']:.4f} p99={smoke_summary['tier2_p99_ms']:.4f}"
        )
        print("Caveat: 12 cases is a smoke-level evaluation sample, not a statistically strong estimate.")

    gen_summary: dict[str, Any] | None = None
    if generated_path is not None:
        gen_p = Path(generated_path)
        if gen_p.exists():
            gen_cases = _load_cases_from_path(gen_p)
        else:
            try:
                gen_cases = generate_dataset(output_path=gen_p)
            except OSError:
                gen_cases = generate_dataset(output_path=None)
        if gen_cases:
            gen_summary = evaluate_cases(gen_cases, policy, judge_mode="always")
            if verbose:
                _print_generated_summary(gen_summary, label="Generated Suite")

    holdout_summary: dict[str, Any] | None = None
    if holdout_path is not None:
        hp = Path(holdout_path)
        h_cases = _load_cases_from_path(hp)
        if not h_cases:
            print(f"\nHoldout directory {hp} contains no JSON/JSONL cases.")
        else:
            holdout_summary = evaluate_cases(h_cases, policy, judge_mode="always")
            if verbose:
                _print_generated_summary(holdout_summary, label="Holdout Suite")
                if gen_summary is not None:
                    print(
                        f"\nDev-vs-Holdout Gap: F1={gen_summary['f1'] - holdout_summary['f1']:+.4f}, "
                        f"Recall={gen_summary['recall'] - holdout_summary['recall']:+.4f}, "
                        f"FPR={holdout_summary['fpr'] - gen_summary['fpr']:+.4f}"
                    )

    return {
        **smoke_summary,
        "smoke": smoke_summary,
        "generated": gen_summary,
        "holdout": holdout_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VoiceAudit evaluation suites.")
    parser.add_argument("--holdout", type=str, default=None, help="Optional path to holdout JSON/JSONL directory.")
    args = parser.parse_args()
    run_evals(holdout_path=args.holdout, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
