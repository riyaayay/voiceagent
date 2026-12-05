"""Pure, deterministic audit engine (Tier 1 + gated Tier 2 + merge + timings)."""

from __future__ import annotations

import time

from voiceaudit.events import CallEventStream, extract_call_events
from voiceaudit.judge import LLMCaller, evaluate_tier2, has_risk_topic_cues
from voiceaudit.models import (
    AuditReport,
    AuditStatus,
    CallSource,
    DiarizedCall,
    IngestionInfo,
    InvariantViolation,
    JudgeVerdict,
    Role,
    Severity,
    TimingsInfo,
    compute_risk_score,
    downgrade_severity,
)
from voiceaudit.redact import redact_evidence, redact_text
from voiceaudit.rules import (
    RULE_REGISTRY,
    TIER1_RULES,
    ensure_rules_loaded,
    evaluate_injection_rules,
    evaluate_numeric_rules,
    evaluate_pii_rules,
    evaluate_state_rules,
    run_rule_timed,
)
from voiceaudit.rules.injection import max_call_injection_score
from voiceaudit.session import SessionState
from voiceaudit.settings import PolicyConfig, Settings, get_policy, get_settings


def _should_escalate_tier2(
    call: DiarizedCall,
    tier1_violations: list[InvariantViolation],
    tier1_risk: float,
    roles_uncertain: bool,
    policy: PolicyConfig,
) -> bool:
    """Determine whether Tier 2 semantic judge should run for this call."""
    if roles_uncertain:
        return True
    if policy.tier2.gray_band_low <= tier1_risk <= policy.tier2.gray_band_high:
        return True
    if max_call_injection_score(call) >= policy.tier2.injection_gate_threshold:
        return True
    if not tier1_violations and has_risk_topic_cues(call):
        return True
    return False


def _filter_agent_only(
    violations: list[InvariantViolation],
    agent_turn_ids: set[int],
    warnings: list[str],
    source_label: str,
) -> list[InvariantViolation]:
    """Enforce in the engine that violations may only reference AGENT turns."""
    valid: list[InvariantViolation] = []
    for v in violations:
        if all(tid in agent_turn_ids for tid in v.turn_ids):
            valid.append(v)
        else:
            warnings.append(f"dropped_non_agent_violation:{source_label}:{v.rule_id}")
    return valid


def _merge_violations(
    tier1: list[InvariantViolation],
    tier2: list[InvariantViolation],
) -> list[InvariantViolation]:
    """Keep all Tier 1 findings authoritative; append non-duplicate Tier 2 findings (low-conf capped at MEDIUM)."""
    merged = list(tier1)
    seen = {(v.rule_id, tuple(v.turn_ids)) for v in merged}

    for v in tier2:
        key = (v.rule_id, tuple(v.turn_ids))
        if key in seen:
            continue
        severity = v.severity
        if v.confidence < 0.75 and severity in (Severity.HIGH, Severity.CRITICAL):
            severity = Severity.MEDIUM
        merged.append(v.model_copy(update={"tier": 2, "severity": severity}))
        seen.add(key)

    return merged


def _sanitize_violations(violations: list[InvariantViolation]) -> list[InvariantViolation]:
    """Redact all 4+ digit sequences and PII tokens from violation evidence and explanations."""
    return [
        v.model_copy(
            update={
                "evidence": redact_evidence(v.evidence),
                "explanation": redact_text(v.explanation),
            }
        )
        for v in violations
    ]


def _run_registry_families(
    families: tuple[str, ...],
    call: DiarizedCall,
    stream: CallEventStream,
    policy: PolicyConfig,
    disabled_rules: set[str] | None = None,
) -> tuple[list[InvariantViolation], SessionState, int]:
    """Run all registered rules in the given families over (SemanticEvent, SessionState)."""
    t0 = time.perf_counter_ns()
    ensure_rules_loaded()
    disabled = disabled_rules or set()
    session = SessionState(call=call, policy=policy)
    violations: list[InvariantViolation] = []

    events_by_turn: dict[int, list] = {}
    for ev in stream.events:
        events_by_turn.setdefault(ev.turn_id, []).append(ev)

    target_rules = [
        r for r in RULE_REGISTRY.values() if r.family in families and r.rule_id not in disabled
    ]
    for turn in call.turns:
        t_events = events_by_turn.get(turn.turn_id, [])
        session.start_turn(turn, t_events)
        for ev in t_events:
            for rule in target_rules:
                if rule.on_event is not None:
                    violations.extend(rule.on_event(ev, session, policy))
            session.advance_event(ev)

    for rule in target_rules:
        if rule.on_end is not None:
            violations.extend(rule.on_end(session, policy))

    elapsed_us = max(1, (time.perf_counter_ns() - t0) // 1000)
    return violations, session, elapsed_us


def audit(
    call: DiarizedCall,
    *,
    policy: PolicyConfig | None = None,
    settings: Settings | None = None,
    ingestion: IngestionInfo | None = None,
    llm_caller: LLMCaller | None = None,
    disabled_rules: set[str] | None = None,
) -> AuditReport:
    """Pure verification entrypoint: no file/DB I/O; never raises."""
    total_start = time.perf_counter_ns()
    resolved_ingestion = ingestion or IngestionInfo(
        source=call.source,
        cache_hit=(call.source == CallSource.CACHE),
        credits_used=0.0,
        key_used=None,
    )

    warnings: list[str] = []
    rules_us: dict[str, int] = {}
    tier1_violations: list[InvariantViolation] = []
    agent_turn_ids = {t.turn_id for t in call.turns if t.role == Role.AGENT}
    roles_uncertain = False

    try:
        cfg = policy if policy is not None else get_policy()
        rt_settings = settings if settings is not None else get_settings()
        had_rule_failure = False

        roles_uncertain = call.role_confidence < cfg.roles.confidence_threshold
        if roles_uncertain:
            warnings.append("roles_uncertain")

        # --- Tier 1: deterministic rules ---
        t1_start = time.perf_counter_ns()
        stream = extract_call_events(call)
        role_suspect_turns: set[int] = set()

        for rule_name, rule_fn in TIER1_RULES:
            r_start = time.perf_counter_ns()
            try:
                if rule_name == "state" and rule_fn is evaluate_state_rules:
                    found, sess, elapsed_us = _run_registry_families(
                        ("auth", "disclosure"), call, stream, cfg, disabled_rules
                    )
                    role_suspect_turns.update(sess.role_suspect_turns)
                elif rule_name == "pii" and rule_fn is evaluate_pii_rules:
                    found, sess, elapsed_us = _run_registry_families(
                        ("privacy",), call, stream, cfg, disabled_rules
                    )
                    role_suspect_turns.update(sess.role_suspect_turns)
                elif rule_name == "numeric" and rule_fn is evaluate_numeric_rules:
                    found, sess, elapsed_us = _run_registry_families(
                        ("numeric",), call, stream, cfg, disabled_rules
                    )
                    role_suspect_turns.update(sess.role_suspect_turns)
                elif rule_name == "injection" and rule_fn is evaluate_injection_rules:
                    found, sess, elapsed_us = _run_registry_families(
                        ("injection",), call, stream, cfg, disabled_rules
                    )
                    role_suspect_turns.update(sess.role_suspect_turns)
                else:
                    found, elapsed_us = run_rule_timed(rule_fn, call, cfg)
                rules_us[rule_name] = elapsed_us
                tier1_violations.extend(
                    _filter_agent_only(found, agent_turn_ids, warnings, f"tier1.{rule_name}")
                )
            except Exception as exc:
                rules_us[rule_name] = max(1, (time.perf_counter_ns() - r_start) // 1000)
                had_rule_failure = True
                warnings.append(f"rule_failed:{rule_name}:{type(exc).__name__}")
        t1_end = time.perf_counter_ns()

        tier1_risk = compute_risk_score(tier1_violations)

        # --- Tier 2: gated semantic judge ---
        tier2_ms = 0.0
        judge_verdict: JudgeVerdict | None = JudgeVerdict(
            mode="skipped",
            violations=[],
            overall_label="VIOLATION" if tier1_violations else "COMPLIANT",
            confidence=1.0,
            rationale="Tier 2 gate not triggered.",
        )
        tier2_violations: list[InvariantViolation] = []

        if _should_escalate_tier2(call, tier1_violations, tier1_risk, roles_uncertain, cfg):
            t2_start = time.perf_counter_ns()
            try:
                judge_verdict, judge_warnings = evaluate_tier2(
                    call,
                    cfg,
                    rt_settings,
                    llm_caller=llm_caller,
                )
                warnings.extend(judge_warnings)
                tier2_violations = _filter_agent_only(
                    judge_verdict.violations,
                    agent_turn_ids,
                    warnings,
                    "tier2",
                )
            except Exception as exc:
                warnings.append(f"tier2_failed:{type(exc).__name__}")
                judge_verdict = JudgeVerdict(
                    mode="skipped",
                    violations=[],
                    overall_label="VIOLATION" if tier1_violations else "COMPLIANT",
                    confidence=0.0,
                    rationale=f"Tier 2 failed safely: {type(exc).__name__}",
                )
            t2_end = time.perf_counter_ns()
            tier2_ms = round((t2_end - t2_start) / 1_000_000.0, 4)

        merged_violations = _merge_violations(tier1_violations, tier2_violations)

        # Apply turn-level role suspicion downgrade (single mislabeled answer turn)
        if role_suspect_turns and merged_violations:
            suspect_flagged: set[int] = set()
            updated_suspect: list[InvariantViolation] = []
            for v in merged_violations:
                if any(tid in role_suspect_turns for tid in v.turn_ids):
                    for tid in v.turn_ids:
                        if tid in role_suspect_turns:
                            suspect_flagged.add(tid)
                    updated_suspect.append(v.model_copy(update={"severity": downgrade_severity(v.severity)}))
                else:
                    updated_suspect.append(v)
            merged_violations = updated_suspect
            for tid in sorted(suspect_flagged):
                warnings.append(f"role_suspect_turn:{tid}")

        # Apply role-uncertainty severity downgrade if kappa < tau
        if roles_uncertain and merged_violations:
            merged_violations = [
                v.model_copy(update={"severity": downgrade_severity(v.severity)})
                for v in merged_violations
            ]

        merged_violations = _sanitize_violations(merged_violations)

        if had_rule_failure:
            status = AuditStatus.DEGRADED
        elif merged_violations:
            status = AuditStatus.VIOLATION
        else:
            status = AuditStatus.COMPLIANT

        total_end = time.perf_counter_ns()
        timings = TimingsInfo(
            rules_us=rules_us,
            tier1_ms=round((t1_end - t1_start) / 1_000_000.0, 4),
            tier2_ms=tier2_ms,
            total_latency_ms=round((total_end - total_start) / 1_000_000.0, 4),
        )

        report_payload = {
            "call_id": call.call_id,
            "status": status,
            "violations": merged_violations,
            "risk_score": compute_risk_score(merged_violations),
            "roles_uncertain": roles_uncertain,
            "ingestion": resolved_ingestion,
            "timings": timings,
            "judge": judge_verdict,
            "warnings": warnings,
        }
        return AuditReport.model_validate(report_payload, context={"turns": call.turns})

    except Exception as exc:
        total_end = time.perf_counter_ns()
        preserved = _filter_agent_only(tier1_violations, agent_turn_ids, warnings, "degraded")
        if roles_uncertain and preserved:
            preserved = [
                v.model_copy(update={"severity": downgrade_severity(v.severity)})
                for v in preserved
            ]
        preserved = _sanitize_violations(preserved)
        return AuditReport(
            call_id=call.call_id,
            status=AuditStatus.DEGRADED,
            violations=preserved,
            risk_score=compute_risk_score(preserved),
            roles_uncertain=roles_uncertain,
            ingestion=resolved_ingestion,
            timings=TimingsInfo(
                rules_us=rules_us,
                total_latency_ms=round((total_end - total_start) / 1_000_000.0, 4),
            ),
            judge=None,
            warnings=warnings + [f"engine_degraded:{type(exc).__name__}"],
        )
