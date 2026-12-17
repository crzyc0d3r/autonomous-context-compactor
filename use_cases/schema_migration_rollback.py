"""Use Case 2: Multi-File Schema Migration with Failed-Verification Rollback.

Demonstrates PhaseGuard transactional protection across overlapping file edits,
failed dry-run verification, transaction rollback via abort_transaction, partial
commits that keep deferred compaction blocked, and clean deferred_flush once all
remaining migration files verify and commit.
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

SLUG = "schema_migration_rollback"
TITLE = "Multi-File Schema Migration with Failed-Verification Rollback"
SUMMARY = (
    "Defers premature mid-migration compaction across overlapping file edits, "
    "failed dry-run verification, rollback aborts, and partial commits until the "
    "entire schema migration verifies cleanly."
)


def build_migration_scenario(
    *,
    seed: int = 42,
    max_tokens: int = 1200,
    diagnostic_chunks: int = 3,
) -> dict[str, Any]:
    """Build a deterministic multi-file database schema migration scenario."""
    validate_seed(seed)
    validated_max, _ = validate_budget_window(max_tokens, 0.85)
    validated_chunks = validate_positive_int(diagnostic_chunks, "diagnostic_chunks")
    if validated_chunks < 2 or validated_chunks > 10:
        raise ValueError(f"diagnostic_chunks must be between 2 and 10, got {validated_chunks}")

    rng = random.Random(seed)
    unit = max(3.0, validated_max / 32.0)

    def scaled(mult: float) -> int:
        jitter_span = max(1, int(round(unit * 0.05)))
        raw = int(round(unit * mult)) + rng.randint(-jitter_span, jitter_span)
        return max(2, min(validated_max // 5, raw))

    files = [
        "db/migrations/0042_invoice_idx.sql",
        "models/invoice.py",
        "services/billing_sync.py",
    ]
    failing_file = files[2]
    hypothesis_id = "H_fk_lock_order"

    pre_failure_chunks = [
        {
            "entry_id": f"mig-explain-{idx}",
            "file_path": files[idx % len(files)],
            "content": (
                f"PostgreSQL EXPLAIN plan {idx} for {files[idx % len(files)]}: "
                f"ShareUpdateExclusiveLock duration={120 + idx * 35}ms on invoices_ledger."
            ),
            "tokens": scaled(2.1),
            "metadata": {"step": "dry_run_plan", "chunk": idx},
        }
        for idx in range(1, validated_chunks + 1)
    ]

    scenario = {
        "migration_id": "MIG-0042-INVOICE-LEDGER",
        "hypothesis_id": hypothesis_id,
        "hypothesis_statement": (
            "HYPOTHESIS H_fk_lock_order: Backfilling invoice_tenant_idx inside the ORM write "
            "transaction acquires AccessExclusiveLock out of order with services/billing_sync.py."
        ),
        "files": files,
        "failing_file": failing_file,
        "system_tokens": scaled(0.6),
        "goal_tokens": scaled(0.6),
        "hypothesis_tokens": scaled(1.0),
        "diff_tokens": scaled(1.5),
        "verification_tokens": scaled(1.0),
        "decision_tokens": scaled(0.8),
        "pre_failure_chunks": pre_failure_chunks,
    }
    return clone_result(scenario)


def _validate_migration_scenario(
    scenario: Mapping[str, Any],
    *,
    max_tokens: int,
) -> dict[str, Any]:
    if not isinstance(scenario, Mapping):
        raise ValueError(f"scenario must be a mapping, got {type(scenario).__name__}")
    copied = dict(scenario)

    migration_id = validate_non_empty_str(copied.get("migration_id"), "scenario.migration_id")
    hyp_id = validate_hypothesis_id(copied.get("hypothesis_id"), "scenario.hypothesis_id")
    hyp_stmt = validate_non_empty_str(copied.get("hypothesis_statement"), "scenario.hypothesis_statement")

    raw_files = validate_unique_str_list(copied.get("files"), "scenario.files", min_len=3, max_len=8)
    files = [f.replace("\\", "/") for f in raw_files]
    if len(set(files)) != len(files):
        raise ValueError("scenario.files contains duplicate normalized paths")

    failing_file = validate_non_empty_str(copied.get("failing_file"), "scenario.failing_file").replace("\\", "/")
    if failing_file not in files:
        raise ValueError(f"scenario.failing_file '{failing_file}' must be in scenario.files")

    system_tokens = validate_token_count(copied.get("system_tokens"), "scenario.system_tokens", max_tokens=max_tokens)
    goal_tokens = validate_token_count(copied.get("goal_tokens"), "scenario.goal_tokens", max_tokens=max_tokens)
    hyp_tokens = validate_token_count(
        copied.get("hypothesis_tokens"), "scenario.hypothesis_tokens", max_tokens=max_tokens
    )
    diff_tokens = validate_token_count(copied.get("diff_tokens"), "scenario.diff_tokens", max_tokens=max_tokens)
    verify_tokens = validate_token_count(
        copied.get("verification_tokens"), "scenario.verification_tokens", max_tokens=max_tokens
    )
    decision_tokens = validate_token_count(
        copied.get("decision_tokens"), "scenario.decision_tokens", max_tokens=max_tokens
    )

    reserved_ids = {
        "mig-sys",
        "mig-goal",
        "mig-hyp",
        "mig-dryrun-fail",
        "mig-rollback-note",
        "mig-retry-patch",
        "mig-verify-pass",
        "mig-decision",
    }
    seen_ids = set(reserved_ids)
    for idx in range(len(files)):
        seen_ids.add(f"mig-diff-{idx}")

    raw_chunks = materialize_non_empty_items(copied.get("pre_failure_chunks"), "scenario.pre_failure_chunks", min_len=1, max_len=32)
    chunks: list[dict[str, Any]] = []
    for idx, ch in enumerate(raw_chunks):
        if not isinstance(ch, Mapping):
            raise ValueError(f"scenario.pre_failure_chunks[{idx}] must be a mapping")
        eid = validate_non_empty_str(ch.get("entry_id"), f"pre_failure_chunks[{idx}].entry_id")
        if eid in seen_ids:
            raise ValueError(f"Duplicate entry_id '{eid}' in migration scenario")
        seen_ids.add(eid)
        fpath = validate_non_empty_str(ch.get("file_path"), f"pre_failure_chunks[{idx}].file_path").replace("\\", "/")
        if fpath not in files:
            raise ValueError(f"pre_failure_chunks[{idx}].file_path '{fpath}' not in scenario.files")
        content = validate_non_empty_str(ch.get("content"), f"pre_failure_chunks[{idx}].content")
        tokens = validate_token_count(ch.get("tokens"), f"pre_failure_chunks[{idx}].tokens", max_tokens=max_tokens)
        meta = validate_json_serializable(ch.get("metadata", {}), f"pre_failure_chunks[{idx}].metadata")
        chunks.append(
            {
                "entry_id": eid,
                "file_path": fpath,
                "content": content,
                "tokens": tokens,
                "metadata": meta,
            }
        )

    return {
        "migration_id": migration_id,
        "hypothesis_id": hyp_id,
        "hypothesis_statement": hyp_stmt,
        "files": files,
        "failing_file": failing_file,
        "system_tokens": system_tokens,
        "goal_tokens": goal_tokens,
        "hypothesis_tokens": hyp_tokens,
        "diff_tokens": diff_tokens,
        "verification_tokens": verify_tokens,
        "decision_tokens": decision_tokens,
        "pre_failure_chunks": chunks,
    }


def run_migration_policy_only(
    *,
    enable_phase_guard: bool,
    scenario: Mapping[str, Any],
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
) -> dict[str, Any]:
    """Run one migration policy (phase-guarded vs unguarded eager compaction) on identical trace."""
    validate_bool(enable_phase_guard, "enable_phase_guard")
    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    resolved_mode = validate_mode(mode)
    clean = _validate_migration_scenario(scenario, max_tokens=validated_max)

    ledger = ImmutableArchiveLedger()
    window = WorkingWindow(max_tokens=validated_max, ledger=ledger, default_tail_entries=2)
    guard = PhaseGuard(initial_phase="schema_analysis")
    policy = CompactionPolicy(
        window=window,
        guard=guard,
        summarizer=DeterministicSummarizer(),
        hard_cap_ratio=validated_ratio,
        target_utilization_ratio=min(0.48, validated_ratio * 0.65),
        default_mode=resolved_mode,
        enable_phase_guard=enable_phase_guard,
        enable_auto_hard_cap=True,
        preserve_active_anchors_on_fallback=enable_phase_guard,
    )

    files: list[str] = clean["files"]
    failing_file: str = clean["failing_file"]
    non_failing_files = [f for f in files if f != failing_file]
    hyp_id: str = clean["hypothesis_id"]
    failing_file_tag = AnchorTag.file_tag(failing_file)
    migration_decision_anchor = "decision:migration_0042_verified"

    max_prompt_tokens = 0

    def observe_prompt_tokens() -> None:
        nonlocal max_prompt_tokens
        toks = sum(msg["tokens"] for msg in window.to_prompt_messages())
        if toks > max_prompt_tokens:
            max_prompt_tokens = toks

    # Phase 1: Migration rules, goal, and root-cause locking hypothesis.
    policy.append_entry(
        role="system",
        content=(
            f"Database Migration Protocol ({clean['migration_id']}): verify dry-run lock checks "
            "across all schema and service files before committing."
        ),
        entry_id="mig-sys",
        tokens=clean["system_tokens"],
        phase="schema_analysis",
        anchors=(AnchorTag.SYSTEM.value,),
        is_pinned=True,
    )
    policy.append_entry(
        role="user",
        content=f"Apply zero-downtime composite index migration across {', '.join(files)}.",
        entry_id="mig-goal",
        tokens=clean["goal_tokens"],
        phase="schema_analysis",
        anchors=(AnchorTag.GOAL.value,),
        is_pinned=True,
    )
    guard.register_hypothesis(hyp_id, clean["hypothesis_statement"])
    policy.append_entry(
        role="assistant",
        content=clean["hypothesis_statement"],
        entry_id="mig-hyp",
        tokens=clean["hypothesis_tokens"],
        phase="schema_analysis",
        hypothesis_id=hyp_id,
    )
    observe_prompt_tokens()

    # Phase 2: Open overlapping file-edit transactions across all 3 migration files.
    guard.set_phase("multi_file_edit")
    for idx, fpath in enumerate(files):
        guard.begin_edit(fpath, hypothesis_id=hyp_id, current_seq=ledger.next_seq)
        policy.append_entry(
            role="assistant",
            content=f"Prepared staged migration diff for {fpath} under {hyp_id}.",
            entry_id=f"mig-diff-{idx}",
            tokens=clean["diff_tokens"],
            phase="multi_file_edit",
            file_path=fpath,
        )
        observe_prompt_tokens()

    for ch in clean["pre_failure_chunks"]:
        policy.append_entry(
            role="tool",
            content=ch["content"],
            entry_id=ch["entry_id"],
            tokens=ch["tokens"],
            phase="multi_file_edit",
            file_path=ch["file_path"],
            metadata=ch["metadata"],
        )
        observe_prompt_tokens()

    # Mid-migration premature compaction request (only passes system + goal anchors).
    mid_req_result = policy.compact_context(
        reason="Trim verbose EXPLAIN plans during multi-file migration",
        keep_anchors=[AnchorTag.SYSTEM.value, AnchorTag.GOAL.value],
        mode=resolved_mode,
    )
    observe_prompt_tokens()

    # Phase 3: Partial commit of first file + dry-run verification failure on failing_file!
    guard.set_phase("dry_run_verification")
    partial_commit_premature_flushes = 0

    first_ok = non_failing_files[0]
    _, flushed_after_first = policy.verify_and_commit(first_ok, passed=True, flush_deferred=True)
    if flushed_after_first is not None:
        partial_commit_premature_flushes += 1

    # Dry-run failure on failing_file: verify_and_commit(passed=False) keeps edit open & blocked!
    policy.append_entry(
        role="tool",
        content=(
            f"Dry-run migration test FAILED on {failing_file}: deadlock detected between "
            "ORM foreign-key check and concurrent index build."
        ),
        entry_id="mig-dryrun-fail",
        tokens=clean["verification_tokens"],
        phase="dry_run_verification",
        file_path=failing_file,
    )
    observe_prompt_tokens()

    failed_tx, flushed_after_fail = policy.verify_and_commit(
        failing_file, passed=False, flush_deferred=True
    )
    if flushed_after_fail is not None:
        partial_commit_premature_flushes += 1

    premature_commit_blocked = False
    try:
        guard.commit_transaction(failing_file, require_verified=True)
    except ValueError:
        premature_commit_blocked = True

    # Rollback diagnostic checkpoint: does active window still hold H_fk_lock_order AND pre-failure diff?
    hyp_available_for_rollback = window.has_hypothesis(hyp_id)
    failing_diff_entry_id = f"mig-diff-{files.index(failing_file)}"
    failing_diff_available = failing_diff_entry_id in window.get_entry_ids()
    hypothesis_checks = [hyp_available_for_rollback]
    anchor_checks = [
        window.has_anchor(AnchorTag.SYSTEM.value),
        window.has_anchor(AnchorTag.GOAL.value),
        window.has_anchor(failing_file_tag),
        window.has_anchor(AnchorTag.file_tag(non_failing_files[1])),
    ]

    # Second compaction attempt while failing_file has failed_verification status.
    retry_defer_res = policy.compact_context(
        reason="Attempt compaction after dry-run failure before rollback completes",
        keep_anchors=[AnchorTag.SYSTEM.value, AnchorTag.GOAL.value],
        mode=resolved_mode,
    )
    failed_verification_blocker_seen = any(
        f"failed_verification:{failing_file}" in r for r in retry_defer_res.blocking_reasons
    )

    # Phase 4: Abort broken transaction, open revised batched backfill, and verify remaining files.
    guard.set_phase("rollback_and_retry")
    aborted_tx = guard.abort_transaction(failing_file)
    policy.append_entry(
        role="assistant",
        content=f"Aborted {aborted_tx.transaction_id} on {failing_file}; switching to batched backfill.",
        entry_id="mig-rollback-note",
        tokens=clean["decision_tokens"],
        phase="rollback_and_retry",
    )

    # Commit intermediate remaining non-failing files while failing_file is reopened.
    guard.begin_edit(failing_file, hypothesis_id=hyp_id, current_seq=ledger.next_seq)
    policy.append_entry(
        role="assistant",
        content=f"Revised {failing_file} to decouple batched backfill outside DDL lock window.",
        entry_id="mig-retry-patch",
        tokens=clean["diff_tokens"],
        phase="rollback_and_retry",
        file_path=failing_file,
    )
    observe_prompt_tokens()

    for other_file in non_failing_files[1:]:
        _, flushed_mid = policy.verify_and_commit(other_file, passed=True, flush_deferred=True)
        if flushed_mid is not None:
            partial_commit_premature_flushes += 1

    # Checkpoint 2: hypothesis still present at final verification sign-off?
    hypothesis_checks.append(window.has_hypothesis(hyp_id))

    policy.append_entry(
        role="tool",
        content=f"All lock-order and zero-downtime dry-run checks passed for {failing_file}.",
        entry_id="mig-verify-pass",
        tokens=clean["verification_tokens"],
        phase="rollback_and_retry",
        anchors=(AnchorTag.VERIFICATION.value,),
    )
    observe_prompt_tokens()

    # Final file commits -> queued deferred compaction flushes cleanly now that blockers == 0!
    _, final_flushed = policy.verify_and_commit(failing_file, passed=True, flush_deferred=True)
    guard.resolve_hypothesis(hyp_id)

    policy.append_entry(
        role="assistant",
        content=(
            f"DECISION {migration_decision_anchor}: Committed all {len(files)} migration files "
            f"after rolling back initial {failing_file} patch."
        ),
        entry_id="mig-decision",
        tokens=clean["decision_tokens"],
        phase="migration_complete",
        anchors=(AnchorTag.DECISION.value, migration_decision_anchor),
    )
    observe_prompt_tokens()

    anchor_checks.extend(
        [
            window.has_anchor(AnchorTag.SYSTEM.value),
            window.has_anchor(AnchorTag.GOAL.value),
            window.has_anchor(migration_decision_anchor),
        ]
    )

    completed_txs = guard.completed_transactions()
    committed_count = sum(1 for tx in completed_txs if tx.status == "committed")
    aborted_count = sum(1 for tx in completed_txs if tx.status == "aborted")
    compaction_events = ledger.list_compaction_events()
    summary_blocks_created = sum(1 for ev in compaction_events if ev.summary_entry_id is not None)

    policy_label = "phase_guarded" if enable_phase_guard else "unguarded_eager"
    telemetry = compute_policy_telemetry(
        policy,
        policy_name=policy_label,
        mode=resolved_mode,
        hypothesis_checks=hypothesis_checks,
        anchor_checks=anchor_checks,
    )

    rollback_context_score = round(
        (int(hyp_available_for_rollback) + int(failing_diff_available)) / 2.0, 6
    )

    return clone_result(
        {
            "policy_kind": policy_label,
            "telemetry": telemetry.to_dict(),
            "summary_blocks_created": summary_blocks_created,
            "mid_migration_request_status": mid_req_result.status,
            "failed_verification_status": failed_tx.status,
            "failed_verification_blocker_seen": failed_verification_blocker_seen,
            "premature_commit_blocked": premature_commit_blocked,
            "partial_commit_premature_flushes": partial_commit_premature_flushes,
            "final_commit_flushed_deferred": (
                final_flushed is not None and final_flushed.triggered_by == "deferred_flush"
            ),
            "hypothesis_available_for_rollback": hyp_available_for_rollback,
            "failing_diff_available_for_rollback": failing_diff_available,
            "rollback_context_retention": rollback_context_score,
            "committed_transactions_recorded": committed_count,
            "aborted_transactions_recorded": aborted_count,
            "max_prompt_tokens_observed": max_prompt_tokens,
            "within_max_tokens_budget": max_prompt_tokens <= validated_max,
            "ledger_integrity_verified": ledger.verify_integrity(),
            "ledger_total_entries": ledger.size,
        }
    )


def run_schema_migration_rollback(
    *,
    seed: int = 42,
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
    scenario: Mapping[str, Any] | None = None,
    run_baseline: bool = True,
) -> dict[str, Any]:
    """Run the transactional multi-file schema migration use case with baseline comparison."""
    validate_seed(seed)
    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    resolved_mode = validate_mode(mode)
    validate_bool(run_baseline, "run_baseline")

    resolved_scenario = (
        _validate_migration_scenario(scenario, max_tokens=validated_max)
        if scenario is not None
        else build_migration_scenario(seed=seed, max_tokens=validated_max)
    )

    guarded = run_migration_policy_only(
        enable_phase_guard=True,
        scenario=resolved_scenario,
        max_tokens=validated_max,
        hard_cap_ratio=validated_ratio,
        mode=resolved_mode,
    )
    unguarded = (
        run_migration_policy_only(
            enable_phase_guard=False,
            scenario=resolved_scenario,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=resolved_mode,
        )
        if run_baseline
        else None
    )

    g_tel = guarded["telemetry"]
    u_tel = unguarded["telemetry"] if unguarded is not None else None

    metrics: dict[str, Any] = {
        "guarded_rollback_context_retention": guarded["rollback_context_retention"],
        "guarded_hypothesis_retention": g_tel["active_hypothesis_retention"],
        "guarded_mid_migration_interruptions": g_tel["mid_task_interruptions"],
        "guarded_deferrals": g_tel["deferred_compactions"],
        "guarded_summary_blocks_created": guarded["summary_blocks_created"],
        "guarded_anchor_fidelity": g_tel["preserved_anchor_fidelity"],
        "partial_commit_premature_flushes": guarded["partial_commit_premature_flushes"],
        "final_commit_flushed_deferred": guarded["final_commit_flushed_deferred"],
        "aborted_transactions_recorded": guarded["aborted_transactions_recorded"],
        "committed_transactions_recorded": guarded["committed_transactions_recorded"],
        "premature_commit_blocked": guarded["premature_commit_blocked"],
        "guarded_tokens_reclaimed": g_tel["tokens_reclaimed"],
        "guarded_compression_ratio": g_tel["compression_ratio"],
        "ledger_integrity_verified": guarded["ledger_integrity_verified"],
        "within_max_tokens_budget": guarded["within_max_tokens_budget"],
    }
    if u_tel is not None and unguarded is not None:
        metrics["unguarded_rollback_context_retention"] = unguarded["rollback_context_retention"]
        metrics["unguarded_hypothesis_retention"] = u_tel["active_hypothesis_retention"]
        metrics["unguarded_anchor_fidelity"] = u_tel["preserved_anchor_fidelity"]
        metrics["unguarded_mid_migration_interruptions"] = u_tel["mid_task_interruptions"]
        metrics["rollback_context_retention_gain"] = round(
            guarded["rollback_context_retention"] - unguarded["rollback_context_retention"], 6
        )
        metrics["interruptions_eliminated"] = (
            u_tel["mid_task_interruptions"] - g_tel["mid_task_interruptions"]
        )

    return clone_result(
        {
            "slug": SLUG,
            "title": TITLE,
            "summary": SUMMARY,
            "metrics": metrics,
            "result": {
                "migration_id": resolved_scenario["migration_id"],
                "files": list(resolved_scenario["files"]),
                "failing_file": resolved_scenario["failing_file"],
                "seed": seed,
                "max_tokens": validated_max,
                "hard_cap_ratio": validated_ratio,
                "mode": resolved_mode.value,
                "guarded": guarded,
                "unguarded_baseline": unguarded,
            },
        }
    )
