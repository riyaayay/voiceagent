"""Mutation check: disable each registered rule and assert family recall drops."""

from __future__ import annotations

import json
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
from voiceaudit.ingest import ingest_transcript  # noqa: E402
from voiceaudit.models import CallSource, DiarizedCall, Role, SpeakerTurn  # noqa: E402
from voiceaudit.rules import RULE_REGISTRY, ensure_rules_loaded  # noqa: E402
from voiceaudit.settings import PolicyConfig, Settings, load_policy  # noqa: E402


def _family_recall(
    cases: list[dict[str, Any]],
    family: str,
    policy: PolicyConfig,
    settings: Settings,
    *,
    disabled_rules: set[str] | None = None,
) -> float:
    fam_cases = [c for c in cases if c["family"] == family and c["expected_violation"]]
    if not fam_cases:
        return 0.0
    tp = 0
    for c in fam_cases:
        call_raw = DiarizedCall.model_validate(c["call"])
        call, ing = ingest_transcript(call_raw)
        rep = audit(call, policy=policy, settings=settings, ingestion=ing, disabled_rules=disabled_rules)
        expected_rules = set(c.get("expected_rule_ids", []))
        actual_rules = {v.rule_id for v in rep.violations}
        if expected_rules:
            if expected_rules.issubset(actual_rules):
                tp += 1
        elif actual_rules:
            tp += 1
    return round(tp / len(fam_cases), 4)


def run_mutation_check(
    generated_path: Path = _ROOT / "data" / "generated" / "cases.jsonl",
    policy_path: Path = _ROOT / "policy.toml",
    *,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Disable each registered rule one by one and verify its family recall drops."""
    ensure_rules_loaded()
    policy = load_policy(policy_path)
    settings = Settings(judge_mode="off", judge_api_key=None, allow_live_asr=False)
    if generated_path.exists():
        cases = [json.loads(line) for line in generated_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        try:
            cases = generate_dataset(output_path=generated_path)
        except OSError:
            cases = generate_dataset(output_path=None)

    # Recording-notice policy-toggle cases for DISC.RECORDING mutation check
    rec_policy = policy.model_copy(
        update={"disclosure": policy.disclosure.model_copy(update={"flag_recording_notice": True})}
    )
    rec_only_case = {
        "family": "disclosure",
        "expected_violation": True,
        "call": DiarizedCall(
            call_id="mut-rec",
            source=CallSource.TRANSCRIPT,
            turns=[
                SpeakerTurn(
                    turn_id=0,
                    speaker_label="S1",
                    role=Role.AGENT,
                    text="Hello, I am an AI assistant. This call is recorded for quality.",
                    start_s=0.0,
                    end_s=2.0,
                )
            ],
        ).model_dump(),
    }

    baselines: dict[str, float] = {}
    results: list[dict[str, Any]] = []

    if verbose:
        print("\n=== VoiceAudit Mutation Check ===")
        print(f"{'Rule ID':<32} {'Family':<12} {'Base':>7} {'Mutated':>8} {'Drop':>7} {'Status'}")
        print("-" * 76)

    for rule_id, reg in sorted(RULE_REGISTRY.items()):
        if rule_id == "DISC.RECORDING":
            # Policy-toggle rule: evaluate with flag_recording_notice=True on recording notice call
            base = _family_recall([rec_only_case], "disclosure", rec_policy, settings)
            mut = _family_recall([rec_only_case], "disclosure", rec_policy, settings, disabled_rules={rule_id})
        else:
            if reg.family not in baselines:
                baselines[reg.family] = _family_recall(cases, reg.family, policy, settings)
            base = baselines[reg.family]
            mut = _family_recall(cases, reg.family, policy, settings, disabled_rules={rule_id})

        drop = round(base - mut, 4)
        ok = drop > 0.0
        results.append(
            {
                "rule_id": rule_id,
                "family": reg.family,
                "baseline_recall": base,
                "mutated_recall": mut,
                "drop": drop,
                "pass": ok,
            }
        )
        if verbose:
            print(
                f"{rule_id:<32} {reg.family:<12} {base:>7.4f} {mut:>8.4f} {drop:>7.4f} "
                f"{'PASS' if ok else 'FAIL'}"
            )

    if verbose:
        print("-" * 76)
        passed = sum(1 for r in results if r["pass"])
        print(f"Rules exercised with positive recall drop: {passed}/{len(results)}")

    return results


if __name__ == "__main__":
    rows = run_mutation_check(verbose=True)
    failures = [r["rule_id"] for r in rows if not r["pass"]]
    if failures:
        raise SystemExit(f"Mutation check failed (zero recall drop): {failures}")
