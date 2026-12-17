"""Use Case 1: Production Incident War-Room Triage & Forensic Recovery.

Demonstrates how autonomous-context-compactor protects active SRE root-cause
hypotheses, open remediation configs, and multi-step mitigation tool plans
across noisy telemetry bursts and an 85% safety-net fallback, while preserving
100% lossless SHA-256 archived telemetry for post-incident forensics.
"""

from __future__ import annotations

import random
from typing import Any, Mapping

from autonomous_compactor.ledger import (
    AnchorTag,
    CompactionMode,
    ImmutableArchiveLedger,
    WorkingWindow,
    validate_non_empty_str,
    validate_positive_int,
)
from autonomous_compactor.llm_adapter import DeterministicSummarizer
from autonomous_compactor.metrics import compute_policy_telemetry
from autonomous_compactor.policy import CompactionPolicy, PhaseGuard
from use_cases._common import (
    clone_result,
    materialize_non_empty_items,
    validate_bool,
    validate_budget_window,
    validate_hypothesis_id,
    validate_json_serializable,
    validate_mode,
    validate_seed,
    validate_token_count,
    validate_unique_str_list,
)

SLUG = "incident_warroom_triage"
TITLE = "Production Incident War-Room Triage & Forensic Recovery"
SUMMARY = (
    "Protects competing SRE root-cause hypotheses, active mitigation tool plans, "
    "and remediation edits across log bursts and 85% emergency compaction while "
    "retaining a lossless SHA-256 forensic archive."
)

_ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def build_incident_scenario(
    *,
    seed: int = 42,
    max_tokens: int = 1200,
    burst_chunks: int = 4,
) -> dict[str, Any]:
    """Build a deterministic seeded P1 checkout-latency incident scenario."""
    validate_seed(seed)
    validated_max, _ = validate_budget_window(max_tokens, 0.85)
    validated_bursts = validate_positive_int(burst_chunks, "burst_chunks")
    if validated_bursts < 2 or validated_bursts > 12:
        raise ValueError(f"burst_chunks must be between 2 and 12, got {validated_bursts}")

    rng = random.Random(seed)
    unit = max(3.0, validated_max / 30.0)

    def scaled(mult: float) -> int:
        jitter_span = max(1, int(round(unit * 0.05)))
        raw = int(round(unit * mult)) + rng.randint(-jitter_span, jitter_span)
        return max(2, min(validated_max // 4, raw))

    refuted_hyp = "H_dns_ttl"
    active_hyp = "H_redis_pool"
    remediation_file = "infra/redis_pool.yaml"
    plan_id = "plan-redis-canary-drain"
    plan_steps = [
        "snapshot_pool_metrics",
        "apply_pool_cap_canary",
        "verify_checkout_p99",
    ]

    triage_logs = [
        {
            "entry_id": f"inc-triage-log-{idx}",
            "role": "tool",
            "content": (
                f"Envoy ingress trace batch {idx}: checkout-api p99={3900 + idx * 210}ms, "
                f"504 upstream timeouts across zone-b workers."
            ),
            "tokens": scaled(2.4),
            "metadata": {"source": "envoy", "batch": idx, "tags": ["p1", "checkout"]},
        }
        for idx in range(1, 5)
    ]

    remediation_logs = [
        {
            "entry_id": f"inc-remed-trace-{idx}",
            "role": "tool",
            "content": (
                f"Redis Sentinel socket audit {idx}: 148/150 idle half-open connections stuck "
                f"in CLOSE_WAIT after primary failover."
            ),
            "tokens": scaled(2.0),
            "metadata": {"source": "redis-cli", "sample": idx},
        }
        for idx in range(1, 4)
    ]

    # Calibrate telemetry burst chunks so that burst ingestion crosses 85% hard-cap mid-remediation.
    burst_target = max(18, int(round((validated_max * 0.72) / validated_bursts)))
    burst_target = min(burst_target, max(18, validated_max // 4))
    burst_logs = [
        {
            "entry_id": f"inc-burst-{idx}",
            "role": "tool",
            "content": (
                f"Prometheus + kubelet spike dump {idx}: container restarts=0, "
                f"redis_pool_wait_seconds_bucket spike across 24 checkout pods."
            ),
            "tokens": max(6, min(validated_max // 3, burst_target + rng.randint(-2, 2))),
            "metadata": {"source": "prometheus", "burst_seq": idx},
        }
        for idx in range(1, validated_bursts + 1)
    ]

    scenario = {
        "incident_id": "INC-2026-4812",
        "service": "checkout-api",
        "refuted_hypothesis": {
            "id": refuted_hyp,
            "statement": (
                "HYPOTHESIS H_dns_ttl: CoreDNS negative-cache TTL expiry caused transient "
                "NXDOMAIN lookups on checkout upstream clusters."
            ),
            "tokens": scaled(0.9),
        },
        "active_hypothesis": {
            "id": active_hyp,
            "statement": (
                "HYPOTHESIS H_redis_pool: Stale Sentinel failover left half-open TCP sockets "
                "pinning checkout-api Redis pool slots until socket_keepalive_timeout fires."
            ),
            "tokens": scaled(1.0),
        },
        "remediation_file": remediation_file,
        "plan_id": plan_id,
        "plan_steps": plan_steps,
        "system_tokens": scaled(0.6),
        "goal_tokens": scaled(0.6),
        "decision_tokens": scaled(0.8),
        "triage_logs": triage_logs,
        "remediation_logs": remediation_logs,
        "burst_logs": burst_logs,
    }
    return clone_result(scenario)


def _validate_log_records(
    records: Any,
    field_name: str,
    *,
    max_tokens: int,
    seen_ids: set[str],
) -> list[dict[str, Any]]:
    raw_items = materialize_non_empty_items(records, field_name, min_len=1, max_len=64)
    cleaned: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{field_name}[{idx}] must be a mapping, got {type(item).__name__}")
        entry_id = validate_non_empty_str(item.get("entry_id"), f"{field_name}[{idx}].entry_id")
        if entry_id in seen_ids:
            raise ValueError(f"Duplicate entry_id '{entry_id}' in incident scenario")
        seen_ids.add(entry_id)

        role = validate_non_empty_str(item.get("role", "tool"), f"{field_name}[{idx}].role").lower()
        if role not in _ALLOWED_ROLES:
            raise ValueError(f"Unsupported role '{role}' in {field_name}[{idx}]")

        content = validate_non_empty_str(item.get("content"), f"{field_name}[{idx}].content")
        tokens = validate_token_count(item.get("tokens"), f"{field_name}[{idx}].tokens", max_tokens=max_tokens)
        metadata = validate_json_serializable(item.get("metadata", {}), f"{field_name}[{idx}].metadata")
        cleaned.append(
            {
                "entry_id": entry_id,
                "role": role,
                "content": content,
                "tokens": tokens,
                "metadata": metadata,
            }
        )
    return cleaned


def _validate_incident_scenario(
    scenario: Mapping[str, Any],
    *,
    max_tokens: int,
) -> dict[str, Any]:
    if not isinstance(scenario, Mapping):
        raise ValueError(f"scenario must be a mapping, got {type(scenario).__name__}")
    copied = dict(scenario)

    incident_id = validate_non_empty_str(copied.get("incident_id"), "scenario.incident_id")
    service = validate_non_empty_str(copied.get("service"), "scenario.service")
    remediation_file = validate_non_empty_str(
        copied.get("remediation_file"), "scenario.remediation_file"
    ).replace("\\", "/")
    plan_id = validate_non_empty_str(copied.get("plan_id"), "scenario.plan_id")
    plan_steps = list(validate_unique_str_list(copied.get("plan_steps"), "scenario.plan_steps", min_len=2, max_len=12))

    refuted_raw = copied.get("refuted_hypothesis")
    active_raw = copied.get("active_hypothesis")
    if not isinstance(refuted_raw, Mapping) or not isinstance(active_raw, Mapping):
        raise ValueError("scenario.refuted_hypothesis and scenario.active_hypothesis must be mappings")

    refuted_id = validate_hypothesis_id(refuted_raw.get("id"), "refuted_hypothesis.id")
    active_id = validate_hypothesis_id(active_raw.get("id"), "active_hypothesis.id")
    if refuted_id == active_id:
        raise ValueError("refuted_hypothesis.id and active_hypothesis.id must be distinct")

    refuted_stmt = validate_non_empty_str(refuted_raw.get("statement"), "refuted_hypothesis.statement")
    active_stmt = validate_non_empty_str(active_raw.get("statement"), "active_hypothesis.statement")
    refuted_tokens = validate_token_count(refuted_raw.get("tokens"), "refuted_hypothesis.tokens", max_tokens=max_tokens)
    active_tokens = validate_token_count(active_raw.get("tokens"), "active_hypothesis.tokens", max_tokens=max_tokens)

    system_tokens = validate_token_count(copied.get("system_tokens"), "scenario.system_tokens", max_tokens=max_tokens)
    goal_tokens = validate_token_count(copied.get("goal_tokens"), "scenario.goal_tokens", max_tokens=max_tokens)
    decision_tokens = validate_token_count(
        copied.get("decision_tokens"), "scenario.decision_tokens", max_tokens=max_tokens
    )

    reserved_ids = {
        "inc-sys",
        "inc-goal",
        "inc-hyp-refuted",
        "inc-hyp-active",
        "inc-dec-refute",
        "inc-remed-patch",
        "inc-verify-p99",
        "inc-dec-canary",
    }
    seen_ids = set(reserved_ids)
    triage_logs = _validate_log_records(
        copied.get("triage_logs"), "scenario.triage_logs", max_tokens=max_tokens, seen_ids=seen_ids
    )
    remediation_logs = _validate_log_records(
        copied.get("remediation_logs"), "scenario.remediation_logs", max_tokens=max_tokens, seen_ids=seen_ids
    )
    burst_logs = _validate_log_records(
        copied.get("burst_logs"), "scenario.burst_logs", max_tokens=max_tokens, seen_ids=seen_ids
    )

    return {
        "incident_id": incident_id,
        "service": service,
        "refuted_hypothesis": {
            "id": refuted_id,
            "statement": refuted_stmt,
            "tokens": refuted_tokens,
        },
        "active_hypothesis": {
            "id": active_id,
            "statement": active_stmt,
            "tokens": active_tokens,
        },
        "remediation_file": remediation_file,
        "plan_id": plan_id,
        "plan_steps": plan_steps,
        "system_tokens": system_tokens,
        "goal_tokens": goal_tokens,
        "decision_tokens": decision_tokens,
        "triage_logs": triage_logs,
        "remediation_logs": remediation_logs,
        "burst_logs": burst_logs,
    }


def run_incident_triage_policy_only(
    *,
    policy_kind: str,
    scenario: Mapping[str, Any],
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
) -> dict[str, Any]:
    """Execute one policy ('opportunistic_guarded' or 'fixed_threshold') on an incident scenario."""
    cleaned_kind = validate_non_empty_str(policy_kind, "policy_kind").lower()
    if cleaned_kind not in ("opportunistic_guarded", "fixed_threshold"):
        raise ValueError("policy_kind must be 'opportunistic_guarded' or 'fixed_threshold'")

    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    resolved_mode = validate_mode(mode)
    clean_scenario = _validate_incident_scenario(scenario, max_tokens=validated_max)

    is_guarded = cleaned_kind == "opportunistic_guarded"
    summarizer = DeterministicSummarizer()
    ledger = ImmutableArchiveLedger()
    window = WorkingWindow(max_tokens=validated_max, ledger=ledger, default_tail_entries=2)
    guard = PhaseGuard(initial_phase="triage_intake")
    policy = CompactionPolicy(
        window=window,
        guard=guard,
        summarizer=summarizer,
        hard_cap_ratio=validated_ratio,
        target_utilization_ratio=min(0.48, validated_ratio * 0.65),
        default_mode=resolved_mode,
        enable_phase_guard=is_guarded,
        enable_auto_hard_cap=True,
        preserve_active_anchors_on_fallback=is_guarded,
    )

    refuted_hyp = clean_scenario["refuted_hypothesis"]
    active_hyp = clean_scenario["active_hypothesis"]
    remediation_file = clean_scenario["remediation_file"]
    plan_id = clean_scenario["plan_id"]
    plan_steps = clean_scenario["plan_steps"]
    refute_anchor = "decision:refute_dns"
    canary_anchor = "decision:canary_verified"
    remediation_file_tag = AnchorTag.file_tag(remediation_file)

    max_prompt_tokens = 0
    expected_content_by_id: dict[str, str] = {}

    def observe_prompt_tokens() -> None:
        nonlocal max_prompt_tokens
        prompt_tokens = sum(msg["tokens"] for msg in window.to_prompt_messages())
        if prompt_tokens > max_prompt_tokens:
            max_prompt_tokens = prompt_tokens

    def record_entry(entry_id: str, content: str) -> None:
        expected_content_by_id[entry_id] = content

    # Phase 1: Triage intake & competing root-cause hypotheses.
    sys_content = (
        f"SRE Incident Protocol for {clean_scenario['incident_id']}: preserve active "
        "hypotheses and rollback safety anchors across all compactions."
    )
    record_entry("inc-sys", sys_content)
    policy.append_entry(
        role="system",
        content=sys_content,
        entry_id="inc-sys",
        tokens=clean_scenario["system_tokens"],
        phase="triage_intake",
        anchors=(AnchorTag.SYSTEM.value,),
        is_pinned=True,
    )
    goal_content = f"Mitigate P1 checkout p99 spike on {clean_scenario['service']} and preserve forensic trail."
    record_entry("inc-goal", goal_content)
    policy.append_entry(
        role="user",
        content=goal_content,
        entry_id="inc-goal",
        tokens=clean_scenario["goal_tokens"],
        phase="triage_intake",
        anchors=(AnchorTag.GOAL.value,),
        is_pinned=True,
    )
    observe_prompt_tokens()

    guard.register_hypothesis(refuted_hyp["id"], refuted_hyp["statement"])
    record_entry("inc-hyp-refuted", refuted_hyp["statement"])
    policy.append_entry(
        role="assistant",
        content=refuted_hyp["statement"],
        entry_id="inc-hyp-refuted",
        tokens=refuted_hyp["tokens"],
        phase="triage_intake",
        hypothesis_id=refuted_hyp["id"],
    )
    guard.register_hypothesis(active_hyp["id"], active_hyp["statement"])
    record_entry("inc-hyp-active", active_hyp["statement"])
    policy.append_entry(
        role="assistant",
        content=active_hyp["statement"],
        entry_id="inc-hyp-active",
        tokens=active_hyp["tokens"],
        phase="triage_intake",
        hypothesis_id=active_hyp["id"],
    )

    for rec in clean_scenario["triage_logs"]:
        record_entry(rec["entry_id"], rec["content"])
        policy.append_entry(
            role=rec["role"],
            content=rec["content"],
            entry_id=rec["entry_id"],
            tokens=rec["tokens"],
            phase="triage_intake",
            metadata=rec["metadata"],
        )
        observe_prompt_tokens()

    # Refute DNS hypothesis and record durable decision anchor at phase boundary.
    guard.resolve_hypothesis(refuted_hyp["id"])
    refute_content = (
        f"DECISION {refute_anchor}: CoreDNS latency stayed <4ms; refuted {refuted_hyp['id']} "
        f"and isolated {active_hyp['id']}."
    )
    record_entry("inc-dec-refute", refute_content)
    policy.append_entry(
        role="assistant",
        content=refute_content,
        entry_id="inc-dec-refute",
        tokens=clean_scenario["decision_tokens"],
        phase="root_cause_isolation",
        anchors=(AnchorTag.DECISION.value, refute_anchor),
    )
    observe_prompt_tokens()

    # Autonomous model-triggered compaction decision at clean triage->remediation transition.
    triage_boundary_compacted = False
    if is_guarded:
        keep_triage = [
            AnchorTag.SYSTEM.value,
            AnchorTag.GOAL.value,
            AnchorTag.DECISION.value,
            refute_anchor,
            AnchorTag.hypothesis_tag(active_hyp["id"]),
        ]
        decision = summarizer.decide_compaction(
            window.get_entries(),
            phase_transition=True,
            has_open_transactions=guard.has_blockers(),
            utilization=window.utilization,
            keep_anchors=keep_triage,
            min_transition_utilization=0.15,
            default_mode=resolved_mode,
        )
        tool_call = decision.to_tool_call()
        if tool_call is not None:
            res = policy.handle_tool_call(tool_call["name"], tool_call["arguments"])
            triage_boundary_compacted = res.status == "compacted"
    observe_prompt_tokens()

    # Phase 2: Canary remediation with open file edit AND pending multi-step tool plan.
    guard.set_phase("canary_remediation")
    guard.begin_edit(remediation_file, hypothesis_id=active_hyp["id"], current_seq=ledger.next_seq)
    guard.register_pending_tool_plan(
        plan_id,
        steps=plan_steps,
        description="Execute staged Redis pool drain and canary latency verification",
        hypothesis_id=active_hyp["id"],
    )

    for rec in clean_scenario["remediation_logs"]:
        record_entry(rec["entry_id"], rec["content"])
        policy.append_entry(
            role=rec["role"],
            content=rec["content"],
            entry_id=rec["entry_id"],
            tokens=rec["tokens"],
            phase="canary_remediation",
            file_path=remediation_file,
            metadata=rec["metadata"],
        )
        observe_prompt_tokens()

    # Mid-remediation compaction probe: guarded policy defers because both edit & tool plan are active.
    mid_remediation_deferral_blockers: list[str] = []
    if is_guarded:
        mid_res = policy.compact_context(
            reason="Mid-remediation compaction check before canary verification",
            keep_anchors=[
                AnchorTag.SYSTEM.value,
                AnchorTag.GOAL.value,
                refute_anchor,
                AnchorTag.hypothesis_tag(active_hyp["id"]),
            ],
            mode=resolved_mode,
        )
        if mid_res.status == "deferred":
            mid_remediation_deferral_blockers = list(mid_res.blocking_reasons)

    # Unexpected high-volume Prometheus/Envoy telemetry burst pushes window past 85% hard cap!
    burst_fallbacks = 0
    for rec in clean_scenario["burst_logs"]:
        record_entry(rec["entry_id"], rec["content"])
        _, fb = policy.append_entry(
            role=rec["role"],
            content=rec["content"],
            entry_id=rec["entry_id"],
            tokens=rec["tokens"],
            phase="canary_remediation",
            metadata=rec["metadata"],
        )
        if fb is not None:
            burst_fallbacks += 1
        observe_prompt_tokens()

    hypothesis_checks: list[bool] = []
    anchor_checks: list[bool] = []

    # Checkpoint 1 (immediately after burst): did active hypothesis, triage decision,
    # and open remediation edit anchors (protected by PhaseGuard.emergency_anchors) survive?
    hyp_retained_after_burst = window.has_hypothesis(active_hyp["id"])
    refute_retained_after_burst = window.has_anchor(refute_anchor)
    remediation_file_retained = window.has_anchor(remediation_file_tag)
    active_edit_retained = window.has_anchor(AnchorTag.ACTIVE_EDIT.value)
    remediation_edit_retained_after_burst = remediation_file_retained and active_edit_retained
    hypothesis_checks.append(hyp_retained_after_burst)
    anchor_checks.append(window.has_anchor(AnchorTag.SYSTEM.value))
    anchor_checks.append(window.has_anchor(AnchorTag.GOAL.value))
    anchor_checks.append(refute_retained_after_burst)
    anchor_checks.append(remediation_file_retained)
    anchor_checks.append(active_edit_retained)

    # Execute remediation steps, advance tool plan, and verify canary p99 recovery.
    remed_patch_content = (
        f"Applied socket_keepalive_timeout=15s and max_idle_conns=64 in {remediation_file} "
        f"guided by {active_hyp['id']}."
    )
    record_entry("inc-remed-patch", remed_patch_content)
    policy.append_entry(
        role="assistant",
        content=remed_patch_content,
        entry_id="inc-remed-patch",
        tokens=clean_scenario["decision_tokens"],
        phase="canary_remediation",
        file_path=remediation_file,
    )
    observe_prompt_tokens()

    for step_idx in range(len(plan_steps) - 1):
        guard.advance_tool_plan(plan_id)

    verify_content = "Canary verification passed: checkout-api p99 returned to 148ms, 504 rate=0.00%."
    record_entry("inc-verify-p99", verify_content)
    policy.append_entry(
        role="tool",
        content=verify_content,
        entry_id="inc-verify-p99",
        tokens=clean_scenario["decision_tokens"],
        phase="canary_remediation",
        anchors=(AnchorTag.VERIFICATION.value,),
    )
    observe_prompt_tokens()

    # Checkpoint 2 (at verification sign-off): active hypothesis still available?
    hypothesis_checks.append(window.has_hypothesis(active_hyp["id"]))

    guard.complete_tool_plan(plan_id)
    policy.verify_and_commit(remediation_file, passed=True, flush_deferred=True)
    guard.resolve_hypothesis(active_hyp["id"])

    canary_content = (
        f"DECISION {canary_anchor}: Promoted {remediation_file} fix to 100% traffic; "
        f"closed {clean_scenario['incident_id']}."
    )
    record_entry("inc-dec-canary", canary_content)
    policy.append_entry(
        role="assistant",
        content=canary_content,
        entry_id="inc-dec-canary",
        tokens=clean_scenario["decision_tokens"],
        phase="postmortem_handoff",
        anchors=(AnchorTag.DECISION.value, canary_anchor),
    )
    observe_prompt_tokens()

    # Final postmortem handoff compaction driven by DeterministicSummarizer.decide_compaction().
    handoff_compacted = False
    if is_guarded:
        guard.set_phase("postmortem_handoff")
        keep_final = [
            AnchorTag.SYSTEM.value,
            AnchorTag.GOAL.value,
            AnchorTag.DECISION.value,
            refute_anchor,
            canary_anchor,
        ]
        final_decision = summarizer.decide_compaction(
            window.get_entries(),
            phase_transition=True,
            has_open_transactions=guard.has_blockers(),
            utilization=window.utilization,
            keep_anchors=keep_final,
            min_transition_utilization=0.10,
            default_mode=resolved_mode,
        )
        final_call = final_decision.to_tool_call()
        if final_call is not None:
            final_res = policy.handle_tool_call(final_call["name"], final_call["arguments"])
            handoff_compacted = final_res.status == "compacted"
    observe_prompt_tokens()

    # Final anchor fidelity checks after handoff.
    anchor_checks.append(window.has_anchor(AnchorTag.SYSTEM.value))
    anchor_checks.append(window.has_anchor(AnchorTag.GOAL.value))
    anchor_checks.append(window.has_anchor(refute_anchor))
    anchor_checks.append(window.has_anchor(canary_anchor))

    # Forensic archive audit over ImmutableArchiveLedger cross-checked against pre-ingestion payloads.
    evicted_entries = ledger.list_evicted_entries()
    recovered_count = 0
    for ev_entry in evicted_entries:
        rec = ledger.get_record(ev_entry.entry_id)
        digest_ok = rec.content_digest == rec.entry.compute_content_digest()
        content_ok = (
            rec.entry.content == expected_content_by_id.get(ev_entry.entry_id)
            if not ev_entry.is_summary
            else bool(rec.entry.content.strip())
        )
        if rec.evicted_by_compaction is not None and digest_ok and content_ok:
            recovered_count += 1
    evicted_recovery_rate = (
        round(recovered_count / len(evicted_entries), 6) if evicted_entries else 1.0
    )
    hyp_archive_entries = ledger.query_by_hypothesis(active_hyp["id"])
    decision_archive_entries = ledger.query_by_anchor(refute_anchor)
    compaction_events = ledger.list_compaction_events()
    summary_blocks_created = sum(1 for ev in compaction_events if ev.summary_entry_id is not None)

    telemetry_mode = resolved_mode if is_guarded else CompactionMode.SLIDING_WINDOW_ANCHORS
    telemetry = compute_policy_telemetry(
        policy,
        policy_name=cleaned_kind,
        mode=telemetry_mode,
        hypothesis_checks=hypothesis_checks,
        anchor_checks=anchor_checks,
    )

    return clone_result(
        {
            "policy_kind": cleaned_kind,
            "telemetry": telemetry.to_dict(),
            "triage_boundary_compacted": triage_boundary_compacted,
            "handoff_compacted": handoff_compacted,
            "summary_blocks_created": summary_blocks_created,
            "mid_remediation_deferral_blockers": mid_remediation_deferral_blockers,
            "burst_fallbacks_triggered": burst_fallbacks,
            "hypothesis_retained_after_burst": hyp_retained_after_burst,
            "refute_decision_retained_after_burst": refute_retained_after_burst,
            "remediation_edit_retained_after_burst": remediation_edit_retained_after_burst,
            "max_prompt_tokens_observed": max_prompt_tokens,
            "within_max_tokens_budget": max_prompt_tokens <= validated_max,
            "forensic_audit": {
                "ledger_integrity_verified": ledger.verify_integrity(),
                "ledger_total_entries": ledger.size,
                "ledger_tip_digest": ledger.tip_digest,
                "compaction_events_recorded": len(compaction_events),
                "evicted_entries_count": len(evicted_entries),
                "evicted_entries_recovered": recovered_count,
                "evicted_recovery_rate": evicted_recovery_rate,
                "archived_hypothesis_entries": len(hyp_archive_entries),
                "archived_refute_decision_entries": len(decision_archive_entries),
            },
        }
    )


def run_incident_triage(
    *,
    seed: int = 42,
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
    scenario: Mapping[str, Any] | None = None,
    run_baseline: bool = True,
) -> dict[str, Any]:
    """Run the production incident triage use case comparing guarded vs fixed-threshold compaction."""
    validate_seed(seed)
    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    resolved_mode = validate_mode(mode)
    validate_bool(run_baseline, "run_baseline")

    resolved_scenario = (
        _validate_incident_scenario(scenario, max_tokens=validated_max)
        if scenario is not None
        else build_incident_scenario(seed=seed, max_tokens=validated_max)
    )

    guarded = run_incident_triage_policy_only(
        policy_kind="opportunistic_guarded",
        scenario=resolved_scenario,
        max_tokens=validated_max,
        hard_cap_ratio=validated_ratio,
        mode=resolved_mode,
    )
    baseline = (
        run_incident_triage_policy_only(
            policy_kind="fixed_threshold",
            scenario=resolved_scenario,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=resolved_mode,
        )
        if run_baseline
        else None
    )

    g_tel = guarded["telemetry"]
    b_tel = baseline["telemetry"] if baseline is not None else None
    g_audit = guarded["forensic_audit"]

    metrics: dict[str, Any] = {
        "guarded_hypothesis_retention": g_tel["active_hypothesis_retention"],
        "guarded_anchor_fidelity": g_tel["preserved_anchor_fidelity"],
        "guarded_hypothesis_retained_after_burst": guarded["hypothesis_retained_after_burst"],
        "guarded_remediation_edit_retained_after_burst": guarded["remediation_edit_retained_after_burst"],
        "guarded_deferrals": g_tel["deferred_compactions"],
        "guarded_opportunistic_compactions": g_tel["opportunistic_compactions"],
        "guarded_summary_blocks_created": guarded["summary_blocks_created"],
        "guarded_burst_fallbacks": guarded["burst_fallbacks_triggered"],
        "guarded_tokens_reclaimed": g_tel["tokens_reclaimed"],
        "guarded_compression_ratio": g_tel["compression_ratio"],
        "forensic_evicted_recovered": g_audit["evicted_entries_recovered"],
        "forensic_recovery_rate": g_audit["evicted_recovery_rate"],
        "ledger_integrity_verified": g_audit["ledger_integrity_verified"],
        "within_max_tokens_budget": guarded["within_max_tokens_budget"],
    }
    if b_tel is not None and baseline is not None:
        metrics["baseline_hypothesis_retention"] = b_tel["active_hypothesis_retention"]
        metrics["baseline_anchor_fidelity"] = b_tel["preserved_anchor_fidelity"]
        metrics["baseline_hypothesis_retained_after_burst"] = baseline["hypothesis_retained_after_burst"]
        metrics["baseline_remediation_edit_retained_after_burst"] = baseline["remediation_edit_retained_after_burst"]
        metrics["baseline_tokens_reclaimed"] = b_tel["tokens_reclaimed"]
        metrics["hypothesis_retention_gain"] = round(
            g_tel["active_hypothesis_retention"] - b_tel["active_hypothesis_retention"], 6
        )
        metrics["anchor_fidelity_gain"] = round(
            g_tel["preserved_anchor_fidelity"] - b_tel["preserved_anchor_fidelity"], 6
        )

    return clone_result(
        {
            "slug": SLUG,
            "title": TITLE,
            "summary": SUMMARY,
            "metrics": metrics,
            "result": {
                "incident_id": resolved_scenario["incident_id"],
                "service": resolved_scenario["service"],
                "seed": seed,
                "max_tokens": validated_max,
                "hard_cap_ratio": validated_ratio,
                "mode": resolved_mode.value,
                "guarded": guarded,
                "baseline": baseline,
            },
        }
    )
