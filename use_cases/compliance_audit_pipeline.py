"""Use Case 3: Long-Horizon Code Security Audit with Ledger Replay & Mode Trade-Offs.

Demonstrates multi-module offline security audits whose cumulative token stream
exceeds window capacity by 3x-8x, driven autonomously via LLMCompactionAdapter
offline decisions and handle_tool_call(), comparing summary_block_replacement,
sliding_window_anchors, and fixed_threshold policies with full SHA-256 ledger
range and evicted-entry replay verification.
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
from autonomous_compactor.llm_adapter import LLMCompactionAdapter
from autonomous_compactor.metrics import compute_policy_telemetry
from autonomous_compactor.policy import CompactionPolicy, PhaseGuard
from use_cases._common import (
    clone_result,
    materialize_non_empty_items,
    validate_bool,
    validate_budget_window,
    validate_hypothesis_id,
    validate_seed,
    validate_token_count,
    validate_unique_str_list,
)

SLUG = "compliance_audit_pipeline"
TITLE = "Long-Horizon Code Security Audit with Ledger Replay & Mode Trade-Offs"
SUMMARY = (
    "Drives long-horizon multi-module security audits exceeding active window capacity "
    "via offline LLMCompactionAdapter decisions, comparing summary replacement, "
    "sliding anchors, and fixed thresholds with lossless SHA-256 ledger replay."
)

_DEFAULT_MODULE_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("auth_oauth", "security/oauth_exchange.py", "PKCE verifier replay window on token exchange"),
    ("crypto_kdf", "security/key_derivation.py", "Weak scrypt cost parameter on legacy import"),
    ("sql_builder", "data/query_builder.py", "Unparameterized ORDER BY identifier interpolation"),
    ("deserializer", "rpc/wire_codec.py", "Unbounded nested frame allocation during decode"),
    ("ssrf_egress", "net/webhook_fetcher.py", "Missing private-CIDR re-check after HTTP 302"),
    ("secrets_vault", "infra/secret_loader.py", "Plaintext token cached in exception repr"),
    ("session_cookie", "web/session_store.py", "Missing SameSite attribute on refresh cookie"),
    ("rbac_policy", "authz/policy_eval.py", "Wildcard tenant scope bypass on empty group list"),
    ("file_upload", "media/archive_extract.py", "Zip slip traversal in nested tar member path"),
    ("rate_limiter", "edge/token_bucket.py", "X-Forwarded-For spoofing bypasses IP key"),
    ("jwt_verify", "auth/jwt_claims.py", "Clock-skew leeway applied twice to nbf claim"),
    ("audit_sink", "logging/event_writer.py", "CRLF injection into structured audit log stream"),
    ("tls_client", "net/mtls_transport.py", "Hostname verification disabled on fallback pool"),
    ("graphql_depth", "api/query_planner.py", "Recursive fragment cycle skips depth cap"),
    ("cache_key", "cache/response_cache.py", "Authorization header omitted from Vary hash"),
    ("webhook_hmac", "billing/webhook_verify.py", "Non-constant-time signature comparison"),
)


def build_audit_workload(
    *,
    seed: int = 42,
    module_count: int = 8,
    max_tokens: int = 1200,
) -> dict[str, Any]:
    """Build a deterministic long-horizon multi-module security audit workload."""
    validate_seed(seed)
    validated_max, _ = validate_budget_window(max_tokens, 0.85)
    validated_count = validate_positive_int(module_count, "module_count")
    if validated_count < 2 or validated_count > 24:
        raise ValueError(f"module_count must be between 2 and 24, got {validated_count}")

    rng = random.Random(seed)
    unit = max(3.0, validated_max / 30.0)

    def scaled(mult: float) -> int:
        jitter_span = max(1, int(round(unit * 0.05)))
        raw = int(round(unit * mult)) + rng.randint(-jitter_span, jitter_span)
        return max(2, min(validated_max // 4, raw))

    # Keep finding entry tokens bounded so accumulated findings fit comfortably within max_tokens.
    finding_budget = max(2, min(scaled(0.6), max(2, validated_max // max(validated_count * 4, 16))))

    modules: list[dict[str, Any]] = []
    for idx in range(validated_count):
        base_name, base_file, base_desc = _DEFAULT_MODULE_CATALOG[idx % len(_DEFAULT_MODULE_CATALOG)]
        suffix = f"_{idx + 1}" if idx >= len(_DEFAULT_MODULE_CATALOG) else ""
        mod_name = f"{base_name}{suffix}"
        file_path = (
            base_file
            if not suffix
            else base_file.replace(".py", f"{suffix}.py")
        )
        hyp_id = f"H_sec_{idx + 1:02d}"
        finding_anchor = f"finding:{mod_name}"
        modules.append(
            {
                "module_name": mod_name,
                "file_path": file_path,
                "hypothesis_id": hyp_id,
                "finding_anchor": finding_anchor,
                "severity": "HIGH" if idx % 2 == 0 else "MEDIUM",
                "issue_summary": base_desc,
                "hypothesis_tokens": scaled(0.85),
                "scan_chunks": [
                    {
                        "chunk_id": f"aud-{idx + 1:02d}-ast",
                        "content": f"AST taint graph for {file_path}: tracked 14 untrusted entrypoints.",
                        "tokens": scaled(3.0),
                    },
                    {
                        "chunk_id": f"aud-{idx + 1:02d}-cfg",
                        "content": f"Control-flow verification trace for {file_path}: flagged {base_desc}.",
                        "tokens": scaled(3.0),
                    },
                    {
                        "chunk_id": f"aud-{idx + 1:02d}-taint",
                        "content": f"Dataflow sink reachability report for {file_path}: confirmed exploitable path.",
                        "tokens": scaled(2.8),
                    },
                    {
                        "chunk_id": f"aud-{idx + 1:02d}-repro",
                        "content": f"Security verification harness for {file_path}: patch confirmed passing.",
                        "tokens": scaled(1.3),
                    },
                ],
                "finding_tokens": finding_budget,
            }
        )

    return clone_result(
        {
            "audit_id": f"SEC-AUDIT-2026-M{validated_count:02d}",
            "system_tokens": scaled(0.55),
            "goal_tokens": scaled(0.55),
            "modules": modules,
        }
    )


def _validate_audit_workload(
    workload: Mapping[str, Any],
    *,
    max_tokens: int,
) -> dict[str, Any]:
    if not isinstance(workload, Mapping):
        raise ValueError(f"workload must be a mapping, got {type(workload).__name__}")
    copied = dict(workload)

    audit_id = validate_non_empty_str(copied.get("audit_id"), "workload.audit_id")
    system_tokens = validate_token_count(copied.get("system_tokens"), "workload.system_tokens", max_tokens=max_tokens)
    goal_tokens = validate_token_count(copied.get("goal_tokens"), "workload.goal_tokens", max_tokens=max_tokens)

    raw_modules = materialize_non_empty_items(copied.get("modules"), "workload.modules", min_len=2, max_len=24)
    seen_mod_names: set[str] = set()
    seen_hyps: set[str] = set()
    seen_anchors: set[str] = set()
    seen_chunk_ids: set[str] = {"aud-sys", "aud-goal"}

    clean_modules: list[dict[str, Any]] = []
    for idx, mod in enumerate(raw_modules):
        if not isinstance(mod, Mapping):
            raise ValueError(f"workload.modules[{idx}] must be a mapping")
        mod_name = validate_non_empty_str(mod.get("module_name"), f"modules[{idx}].module_name")
        if mod_name in seen_mod_names:
            raise ValueError(f"Duplicate module_name '{mod_name}' in audit workload")
        seen_mod_names.add(mod_name)

        file_path = validate_non_empty_str(mod.get("file_path"), f"modules[{idx}].file_path").replace("\\", "/")
        hyp_id = validate_hypothesis_id(mod.get("hypothesis_id"), f"modules[{idx}].hypothesis_id")
        if hyp_id in seen_hyps:
            raise ValueError(f"Duplicate hypothesis_id '{hyp_id}' in audit workload")
        seen_hyps.add(hyp_id)

        finding_anchor = validate_unique_str_list(
            [mod.get("finding_anchor")], f"modules[{idx}].finding_anchor", as_anchor_tags=True
        )[0]
        if finding_anchor in seen_anchors:
            raise ValueError(f"Duplicate finding_anchor '{finding_anchor}' in audit workload")
        seen_anchors.add(finding_anchor)

        severity = validate_non_empty_str(mod.get("severity", "HIGH"), f"modules[{idx}].severity").upper()
        issue_summary = validate_non_empty_str(mod.get("issue_summary"), f"modules[{idx}].issue_summary")
        hyp_tokens = validate_token_count(
            mod.get("hypothesis_tokens"), f"modules[{idx}].hypothesis_tokens", max_tokens=max_tokens
        )
        finding_tokens = validate_token_count(
            mod.get("finding_tokens"), f"modules[{idx}].finding_tokens", max_tokens=max_tokens
        )

        # Reserve deterministic per-module entry IDs.
        for reserved in (f"aud-{idx + 1:02d}-hyp", f"aud-{idx + 1:02d}-finding"):
            if reserved in seen_chunk_ids:
                raise ValueError(f"Entry ID collision '{reserved}' in audit workload")
            seen_chunk_ids.add(reserved)

        raw_chunks = materialize_non_empty_items(
            mod.get("scan_chunks"), f"modules[{idx}].scan_chunks", min_len=1, max_len=12
        )
        clean_chunks: list[dict[str, Any]] = []
        for c_idx, ch in enumerate(raw_chunks):
            if not isinstance(ch, Mapping):
                raise ValueError(f"modules[{idx}].scan_chunks[{c_idx}] must be a mapping")
            cid = validate_non_empty_str(ch.get("chunk_id"), f"modules[{idx}].scan_chunks[{c_idx}].chunk_id")
            if cid in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id '{cid}' in audit workload")
            seen_chunk_ids.add(cid)
            content = validate_non_empty_str(ch.get("content"), f"modules[{idx}].scan_chunks[{c_idx}].content")
            tokens = validate_token_count(
                ch.get("tokens"), f"modules[{idx}].scan_chunks[{c_idx}].tokens", max_tokens=max_tokens
            )
            clean_chunks.append({"chunk_id": cid, "content": content, "tokens": tokens})

        clean_modules.append(
            {
                "module_name": mod_name,
                "file_path": file_path,
                "hypothesis_id": hyp_id,
                "finding_anchor": finding_anchor,
                "severity": severity,
                "issue_summary": issue_summary,
                "hypothesis_tokens": hyp_tokens,
                "scan_chunks": clean_chunks,
                "finding_tokens": finding_tokens,
            }
        )

    return {
        "audit_id": audit_id,
        "system_tokens": system_tokens,
        "goal_tokens": goal_tokens,
        "modules": clean_modules,
    }


def run_audit_strategy_only(
    *,
    strategy: str,
    workload: Mapping[str, Any],
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
) -> dict[str, Any]:
    """Run one compaction strategy ('summary_block_replacement', 'sliding_window_anchors', or 'fixed_threshold')."""
    cleaned_strategy = validate_non_empty_str(strategy, "strategy").lower()
    if cleaned_strategy not in (
        CompactionMode.SUMMARY_BLOCK_REPLACEMENT.value,
        CompactionMode.SLIDING_WINDOW_ANCHORS.value,
        "fixed_threshold",
    ):
        raise ValueError(
            "strategy must be 'summary_block_replacement', 'sliding_window_anchors', or 'fixed_threshold'"
        )

    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    clean_workload = _validate_audit_workload(workload, max_tokens=validated_max)

    is_opportunistic = cleaned_strategy != "fixed_threshold"
    compaction_mode = (
        CompactionMode.from_value(cleaned_strategy)
        if is_opportunistic
        else CompactionMode.SLIDING_WINDOW_ANCHORS
    )

    # Strictly offline adapter with empty env -> zero network calls.
    adapter = LLMCompactionAdapter(provider="offline", offline_only=True, env={})
    ledger = ImmutableArchiveLedger()
    window = WorkingWindow(max_tokens=validated_max, ledger=ledger, default_tail_entries=2)
    guard = PhaseGuard(initial_phase="audit_init")
    policy = CompactionPolicy(
        window=window,
        guard=guard,
        summarizer=adapter,
        hard_cap_ratio=validated_ratio,
        target_utilization_ratio=min(0.48, validated_ratio * 0.65),
        default_mode=compaction_mode,
        enable_phase_guard=is_opportunistic,
        enable_auto_hard_cap=True,
        preserve_active_anchors_on_fallback=is_opportunistic,
    )

    max_prompt_tokens = 0

    def observe_prompt_tokens() -> None:
        nonlocal max_prompt_tokens
        toks = sum(msg["tokens"] for msg in window.to_prompt_messages())
        if toks > max_prompt_tokens:
            max_prompt_tokens = toks

    policy.append_entry(
        role="system",
        content=(
            f"Security Compliance Audit Protocol ({clean_workload['audit_id']}): verify every "
            "remediation patch and retain all confirmed finding anchors across module handoffs."
        ),
        entry_id="aud-sys",
        tokens=clean_workload["system_tokens"],
        phase="audit_init",
        anchors=(AnchorTag.SYSTEM.value,),
        is_pinned=True,
    )
    policy.append_entry(
        role="user",
        content=f"Complete security audit across {len(clean_workload['modules'])} codebase modules.",
        entry_id="aud-goal",
        tokens=clean_workload["goal_tokens"],
        phase="audit_init",
        anchors=(AnchorTag.GOAL.value,),
        is_pinned=True,
    )
    observe_prompt_tokens()

    hypothesis_checks: list[bool] = []
    anchor_checks: list[bool] = []
    confirmed_finding_anchors: list[str] = []
    adapter_triggered_compactions = 0

    for idx, mod in enumerate(clean_workload["modules"], start=1):
        phase_name = f"audit_{mod['module_name']}"
        guard.set_phase(phase_name)
        hyp_id = mod["hypothesis_id"]
        file_path = mod["file_path"]
        finding_anchor = mod["finding_anchor"]

        guard.register_hypothesis(hyp_id, f"Investigate {mod['issue_summary']} in {file_path}")
        policy.append_entry(
            role="assistant",
            content=f"HYPOTHESIS {hyp_id}: {mod['issue_summary']} in {file_path}.",
            entry_id=f"aud-{idx:02d}-hyp",
            tokens=mod["hypothesis_tokens"],
            phase=phase_name,
            hypothesis_id=hyp_id,
        )
        guard.begin_edit(file_path, hypothesis_id=hyp_id, current_seq=ledger.next_seq)
        observe_prompt_tokens()

        for chunk in mod["scan_chunks"]:
            policy.append_entry(
                role="tool",
                content=chunk["content"],
                entry_id=chunk["chunk_id"],
                tokens=chunk["tokens"],
                phase=phase_name,
                file_path=file_path,
            )
            observe_prompt_tokens()

        # Mid-module check: is active security hypothesis still available before verification?
        hypothesis_checks.append(window.has_hypothesis(hyp_id))

        # Verify & commit remediation for this module, then resolve transient hypothesis.
        policy.verify_and_commit(file_path, passed=True, flush_deferred=True)
        guard.resolve_hypothesis(hyp_id)

        policy.append_entry(
            role="assistant",
            content=(
                f"FINDING [{mod['severity']}] {finding_anchor}: remediated "
                f"{mod['issue_summary']} in {file_path}."
            ),
            entry_id=f"aud-{idx:02d}-finding",
            tokens=mod["finding_tokens"],
            phase=phase_name,
            anchors=(AnchorTag.DECISION.value, finding_anchor),
        )
        confirmed_finding_anchors.append(finding_anchor)
        observe_prompt_tokens()

        # Autonomous compaction decision at clean module boundary via LLMCompactionAdapter.
        if is_opportunistic:
            keep_anchors = [
                AnchorTag.SYSTEM.value,
                AnchorTag.GOAL.value,
                AnchorTag.DECISION.value,
            ] + list(confirmed_finding_anchors)
            decision = adapter.decide_compaction(
                window.get_entries(),
                phase_transition=True,
                has_open_transactions=guard.has_blockers(),
                utilization=window.utilization,
                keep_anchors=keep_anchors,
                default_mode=compaction_mode,
            )
            tool_call = decision.to_tool_call()
            if tool_call is not None:
                res = policy.handle_tool_call(tool_call["name"], tool_call["arguments"])
                if res.status == "compacted":
                    adapter_triggered_compactions += 1
        observe_prompt_tokens()

        # Check whether prior confirmed findings remain accessible in the active window.
        anchor_checks.append(window.has_anchor(AnchorTag.SYSTEM.value))
        anchor_checks.append(window.has_anchor(AnchorTag.GOAL.value))
        for f_anchor in confirmed_finding_anchors:
            anchor_checks.append(window.has_anchor(f_anchor))

    # Final confirmed finding recall in the active window at end of audit.
    final_findings_present = sum(1 for fa in confirmed_finding_anchors if window.has_anchor(fa))
    final_finding_recall = round(final_findings_present / len(confirmed_finding_anchors), 6)

    # Full SHA-256 archive replay verification.
    replayed_entries = ledger.query_by_range(1, ledger.next_seq - 1)
    monotonic_seq_ok = all(
        replayed_entries[i].seq < replayed_entries[i + 1].seq
        for i in range(len(replayed_entries) - 1)
    )
    compaction_events = ledger.list_compaction_events()
    evicted_ids_all: list[str] = []
    for ev in compaction_events:
        evicted_ids_all.extend(ev.evicted_entry_ids)

    unique_evicted_ids = list(dict.fromkeys(evicted_ids_all))
    evicted_verified = 0
    for eid in unique_evicted_ids:
        rec = ledger.get_record(eid)
        if (
            rec.evicted_by_compaction is not None
            and rec.content_digest == rec.entry.compute_content_digest()
        ):
            evicted_verified += 1
    evicted_recovery_rate = (
        round(evicted_verified / len(unique_evicted_ids), 6) if unique_evicted_ids else 1.0
    )
    summary_blocks_created = sum(1 for ev in compaction_events if ev.summary_entry_id is not None)
    finding_archive_hits = sum(
        1 for fa in confirmed_finding_anchors if len(ledger.query_by_anchor(fa)) >= 1
    )

    telemetry = compute_policy_telemetry(
        policy,
        policy_name=cleaned_strategy,
        mode=compaction_mode,
        hypothesis_checks=hypothesis_checks,
        anchor_checks=anchor_checks,
    )

    expansion_factor = round(policy.total_tokens_ingested / validated_max, 4)

    return clone_result(
        {
            "strategy": cleaned_strategy,
            "telemetry": telemetry.to_dict(),
            "context_expansion_factor": expansion_factor,
            "adapter_active_provider": adapter.active_provider,
            "adapter_live_calls": adapter.live_calls,
            "adapter_triggered_compactions": adapter_triggered_compactions,
            "summary_blocks_created": summary_blocks_created,
            "final_finding_recall": final_finding_recall,
            "final_findings_present": final_findings_present,
            "total_findings": len(confirmed_finding_anchors),
            "max_prompt_tokens_observed": max_prompt_tokens,
            "within_max_tokens_budget": max_prompt_tokens <= validated_max,
            "archive_replay": {
                "ledger_integrity_verified": ledger.verify_integrity(),
                "replayed_entries_count": len(replayed_entries),
                "monotonic_seq_verified": monotonic_seq_ok,
                "compaction_events_count": len(compaction_events),
                "unique_evicted_entries": len(unique_evicted_ids),
                "evicted_entries_verified": evicted_verified,
                "evicted_recovery_rate": evicted_recovery_rate,
                "archived_findings_retrievable": finding_archive_hits,
                "ledger_tip_digest": ledger.tip_digest,
            },
        }
    )


def run_compliance_audit_pipeline(
    *,
    seed: int = 42,
    module_count: int = 8,
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    workload: Mapping[str, Any] | None = None,
    include_all_strategies: bool = True,
) -> dict[str, Any]:
    """Run long-horizon multi-module compliance audit comparing compaction strategies and archive replay."""
    validate_seed(seed)
    validated_count = validate_positive_int(module_count, "module_count")
    if validated_count < 2 or validated_count > 24:
        raise ValueError(f"module_count must be between 2 and 24, got {validated_count}")
    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    validate_bool(include_all_strategies, "include_all_strategies")

    resolved_workload = (
        _validate_audit_workload(workload, max_tokens=validated_max)
        if workload is not None
        else build_audit_workload(seed=seed, module_count=validated_count, max_tokens=validated_max)
    )

    summary_res = run_audit_strategy_only(
        strategy=CompactionMode.SUMMARY_BLOCK_REPLACEMENT.value,
        workload=resolved_workload,
        max_tokens=validated_max,
        hard_cap_ratio=validated_ratio,
    )
    sliding_res = (
        run_audit_strategy_only(
            strategy=CompactionMode.SLIDING_WINDOW_ANCHORS.value,
            workload=resolved_workload,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
        )
        if include_all_strategies
        else None
    )
    fixed_res = (
        run_audit_strategy_only(
            strategy="fixed_threshold",
            workload=resolved_workload,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
        )
        if include_all_strategies
        else None
    )

    s_tel = summary_res["telemetry"]
    s_rep = summary_res["archive_replay"]

    metrics: dict[str, Any] = {
        "module_count": len(resolved_workload["modules"]),
        "context_expansion_factor": summary_res["context_expansion_factor"],
        "summary_mode_finding_recall": summary_res["final_finding_recall"],
        "summary_mode_anchor_fidelity": s_tel["preserved_anchor_fidelity"],
        "summary_mode_hypothesis_retention": s_tel["active_hypothesis_retention"],
        "summary_mode_interruptions": s_tel["mid_task_interruptions"],
        "summary_mode_tokens_reclaimed": s_tel["tokens_reclaimed"],
        "summary_mode_blocks_created": summary_res["summary_blocks_created"],
        "adapter_live_calls": summary_res["adapter_live_calls"],
        "archive_replay_entries_verified": s_rep["replayed_entries_count"],
        "archive_evicted_recovery_rate": s_rep["evicted_recovery_rate"],
        "ledger_integrity_verified": s_rep["ledger_integrity_verified"],
        "within_max_tokens_budget": summary_res["within_max_tokens_budget"],
    }
    if sliding_res is not None:
        sl_tel = sliding_res["telemetry"]
        metrics["sliding_mode_finding_recall"] = sliding_res["final_finding_recall"]
        metrics["sliding_mode_anchor_fidelity"] = sl_tel["preserved_anchor_fidelity"]
        metrics["sliding_mode_tokens_reclaimed"] = sl_tel["tokens_reclaimed"]
    if fixed_res is not None:
        f_tel = fixed_res["telemetry"]
        metrics["fixed_baseline_finding_recall"] = fixed_res["final_finding_recall"]
        metrics["fixed_baseline_anchor_fidelity"] = f_tel["preserved_anchor_fidelity"]
        metrics["fixed_baseline_hypothesis_retention"] = f_tel["active_hypothesis_retention"]
        metrics["fixed_baseline_interruptions"] = f_tel["mid_task_interruptions"]
        metrics["finding_recall_gain_vs_fixed"] = round(
            summary_res["final_finding_recall"] - fixed_res["final_finding_recall"], 6
        )
        metrics["interruptions_eliminated_vs_fixed"] = (
            f_tel["mid_task_interruptions"] - s_tel["mid_task_interruptions"]
        )

    return clone_result(
        {
            "slug": SLUG,
            "title": TITLE,
            "summary": SUMMARY,
            "metrics": metrics,
            "result": {
                "audit_id": resolved_workload["audit_id"],
                "seed": seed,
                "module_count": len(resolved_workload["modules"]),
                "max_tokens": validated_max,
                "hard_cap_ratio": validated_ratio,
                "summary_block_replacement": summary_res,
                "sliding_window_anchors": sliding_res,
                "fixed_threshold_baseline": fixed_res,
            },
        }
    )
