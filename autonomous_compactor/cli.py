"""Command-line interface for autonomous context compaction simulations and benchmarks."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Any, Sequence, TextIO

from autonomous_compactor.ledger import (
    AnchorTag,
    CompactionMode,
    ImmutableArchiveLedger,
    WorkingWindow,
    validate_positive_int,
    validate_ratio,
)
from autonomous_compactor.llm_adapter import DeterministicSummarizer
from autonomous_compactor.metrics import SessionComparisonReport, compare_policies
from autonomous_compactor.policy import CompactionPolicy, PhaseGuard


def run_guard_demo(
    *,
    max_tokens: int = 1000,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
) -> dict[str, Any]:
    """Run deterministic 3-stage demonstration of PhaseGuard deferral, flush, and 85% fallback."""
    validate_positive_int(max_tokens, "max_tokens")
    if max_tokens < 100:
        raise ValueError("max_tokens for demo-guard must be >= 100")
    validate_ratio(hard_cap_ratio, "hard_cap_ratio")
    resolved_mode = CompactionMode.from_value(mode)

    ledger = ImmutableArchiveLedger()
    window = WorkingWindow(max_tokens=max_tokens, ledger=ledger, default_tail_entries=2)
    guard = PhaseGuard(initial_phase="refactor_router")
    policy = CompactionPolicy(
        window=window,
        guard=guard,
        summarizer=DeterministicSummarizer(),
        hard_cap_ratio=hard_cap_ratio,
        default_mode=resolved_mode,
    )

    if policy.hard_cap_tokens < 16:
        raise ValueError(
            f"hard_cap_ratio ({hard_cap_ratio}) yields hard_cap_tokens={policy.hard_cap_tokens}, "
            "which is too small to run the 3-stage guard demonstration (requires hard_cap_tokens >= 16)"
        )
    step_unit = max(1, min(max_tokens // 20, policy.hard_cap_tokens // 14))
    policy.append_entry(
        role="system",
        content="Verify all file edits before compacting active working state.",
        entry_id="demo-sys",
        tokens=step_unit,
        anchors=(AnchorTag.SYSTEM.value,),
        is_pinned=True,
    )
    policy.append_entry(
        role="user",
        content="Refactor request router and worker queue backpressure handling.",
        entry_id="demo-goal",
        tokens=step_unit,
        anchors=(AnchorTag.GOAL.value,),
        is_pinned=True,
    )
    policy.append_entry(
        role="assistant",
        content="HYPOTHESIS H_guard: Route table reload mutates shared dict without copy-on-write.",
        entry_id="demo-hyp-1",
        tokens=step_unit,
        hypothesis_id="H_guard",
    )

    guard.begin_edit("src/router.py", hypothesis_id="H_guard", current_seq=ledger.next_seq)
    for idx in range(1, 5):
        policy.append_entry(
            role="tool",
            content=f"Diagnostic trace chunk {idx} from src/router.py concurrency harness.",
            entry_id=f"demo-trace-{idx}",
            tokens=int(round(step_unit * 2.0)),
            file_path="src/router.py",
        )

    entries_before_defer = window.entry_count
    deferred_res = policy.compact_context(
        reason="Opportunistic check during router edit",
        keep_anchors=[
            AnchorTag.SYSTEM.value,
            AnchorTag.GOAL.value,
            AnchorTag.hypothesis_tag("H_guard"),
        ],
        mode=resolved_mode,
    )
    entries_after_defer = window.entry_count

    _, flushed_res = policy.verify_and_commit("src/router.py", passed=True, flush_deferred=True)
    guard.resolve_hypothesis("H_guard")
    if flushed_res is None:
        raise RuntimeError("Expected queued deferred compaction to flush after verification")

    # Stage 3: Trigger automatic 85% hard-cap safety-net fallback without invoking compact_context.
    guard.set_phase("worker_backpressure")
    policy.append_entry(
        role="assistant",
        content="HYPOTHESIS H_spike: Unbounded retry queue starves heartbeat consumer thread.",
        entry_id="demo-hyp-2",
        tokens=step_unit,
        hypothesis_id="H_spike",
    )
    guard.begin_edit("src/worker.py", hypothesis_id="H_spike", current_seq=ledger.next_seq)

    fallback_event = None
    margin = max_tokens - policy.hard_cap_tokens
    raw_chunk = max(2, int(round(policy.hard_cap_tokens * 0.18)))
    spike_chunk = min(margin, raw_chunk) if margin >= 2 else raw_chunk
    for spike_idx in range(1, 16):
        _, maybe_fallback = policy.append_entry(
            role="tool",
            content=f"Large profiling dump {spike_idx} for src/worker.py queue saturation.",
            entry_id=f"demo-spike-{spike_idx}",
            tokens=spike_chunk,
            file_path="src/worker.py",
        )
        if maybe_fallback is not None:
            fallback_event = maybe_fallback
            break

    if fallback_event is None:
        raise RuntimeError("Expected 85% hard-cap safety-net fallback to trigger during spike")

    return {
        "max_tokens": max_tokens,
        "hard_cap_ratio": hard_cap_ratio,
        "hard_cap_tokens": policy.hard_cap_tokens,
        "mode": resolved_mode.value,
        "stage_1_mid_refactor_deferral": {
            "status": deferred_res.status,
            "triggered_by": deferred_res.triggered_by,
            "entries_before": entries_before_defer,
            "entries_after": entries_after_defer,
            "tokens_reclaimed": deferred_res.tokens_reclaimed,
            "blocking_reasons": list(deferred_res.blocking_reasons),
        },
        "stage_2_post_verification_flush": {
            "status": flushed_res.status,
            "triggered_by": flushed_res.triggered_by,
            "tokens_before": flushed_res.tokens_before,
            "tokens_after": flushed_res.tokens_after,
            "tokens_reclaimed": flushed_res.tokens_reclaimed,
            "mid_task_interruption": flushed_res.mid_task_interruption,
        },
        "stage_3_hard_cap_fallback": {
            "status": fallback_event.status,
            "triggered_by": fallback_event.triggered_by,
            "tokens_before": fallback_event.tokens_before,
            "tokens_after": fallback_event.tokens_after,
            "tokens_reclaimed": fallback_event.tokens_reclaimed,
            "below_hard_cap_after": fallback_event.tokens_after < policy.hard_cap_tokens,
            "active_hypothesis_retained": window.has_hypothesis("H_spike"),
        },
        "ledger_integrity_verified": ledger.verify_integrity(),
        "ledger_total_entries": ledger.size,
    }


def run_multi_seed_benchmark(
    *,
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
) -> dict[str, Any]:
    """Run multi-seed head-to-head comparisons between opportunistic and fixed-threshold policies."""
    if not seeds:
        raise ValueError("seeds must contain at least one integer seed")
    resolved_mode = CompactionMode.from_value(mode)
    reports: list[SessionComparisonReport] = []
    for seed in seeds:
        reports.append(
            compare_policies(
                seed=seed,
                max_tokens=max_tokens,
                hard_cap_ratio=hard_cap_ratio,
                mode=resolved_mode,
            )
        )

    count = len(reports)
    avg_opp_hyp = sum(r.opportunistic.active_hypothesis_retention for r in reports) / count
    avg_fix_hyp = sum(r.fixed_threshold.active_hypothesis_retention for r in reports) / count
    avg_opp_anc = sum(r.opportunistic.preserved_anchor_fidelity for r in reports) / count
    avg_fix_anc = sum(r.fixed_threshold.preserved_anchor_fidelity for r in reports) / count
    total_opp_int = sum(r.opportunistic.mid_task_interruptions for r in reports)
    total_fix_int = sum(r.fixed_threshold.mid_task_interruptions for r in reports)
    total_deferrals = sum(r.opportunistic.deferred_compactions for r in reports)

    return {
        "seeds": [int(s) for s in seeds],
        "max_tokens": max_tokens,
        "hard_cap_ratio": hard_cap_ratio,
        "mode": resolved_mode.value,
        "aggregate": {
            "runs": count,
            "mean_opportunistic_hypothesis_retention": round(avg_opp_hyp, 6),
            "mean_fixed_hypothesis_retention": round(avg_fix_hyp, 6),
            "mean_hypothesis_retention_gain": round(avg_opp_hyp - avg_fix_hyp, 6),
            "mean_opportunistic_anchor_fidelity": round(avg_opp_anc, 6),
            "mean_fixed_anchor_fidelity": round(avg_fix_anc, 6),
            "total_opportunistic_mid_task_interruptions": total_opp_int,
            "total_fixed_mid_task_interruptions": total_fix_int,
            "total_guard_deferrals": total_deferrals,
            "all_ledgers_verified": all(
                r.opportunistic.ledger_integrity_verified
                and r.fixed_threshold.ledger_integrity_verified
                for r in reports
            ),
        },
        "per_seed": [r.to_dict() for r in reports],
    }


def _parse_seeds_arg(raw_seeds: str) -> list[int]:
    parts = [part.strip() for part in raw_seeds.split(",") if part.strip()]
    if not parts:
        raise ValueError("--seeds must specify at least one comma-separated integer")
    parsed: list[int] = []
    for part in parts:
        try:
            parsed.append(int(part))
        except ValueError as exc:
            raise ValueError(f"Invalid integer seed '{part}' in --seeds") from exc
    return parsed


def _add_common_flags(parser: argparse.ArgumentParser, *, default_max_tokens: int) -> None:
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=default_max_tokens,
        help=f"Maximum active working window token budget (default: {default_max_tokens}).",
    )
    parser.add_argument(
        "--hard-cap",
        type=float,
        default=0.85,
        help="Emergency safety-net fallback ratio in (0, 1] (default: 0.85).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=CompactionMode.SUMMARY_BLOCK_REPLACEMENT.value,
        choices=[m.value for m in CompactionMode],
        help="Compaction mode to apply.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic JSON output.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI ArgumentParser."""
    parser = argparse.ArgumentParser(
        prog="autonomous_compactor",
        description=(
            "Opportunistic model-triggered context compaction with phase-boundary guards "
            "and 85%% hard-cap safety-net fallback."
        ),
    )
    subparsers = parser.add_subparsers(dest="command")

    sim_parser = subparsers.add_parser(
        "simulate",
        help="Run deterministic 3-task coding session comparison (default command).",
    )
    sim_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic simulation seed (default: 42).",
    )
    _add_common_flags(sim_parser, default_max_tokens=1200)

    demo_parser = subparsers.add_parser(
        "demo-guard",
        help="Demonstrate mid-refactor PhaseGuard deferral, verification flush, and 85%% fallback.",
    )
    _add_common_flags(demo_parser, default_max_tokens=1000)

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run multi-seed head-to-head benchmark across 3-task coding sessions.",
    )
    bench_parser.add_argument(
        "--seeds",
        type=str,
        default="42,101,202,303,404",
        help="Comma-separated integer seeds (default: 42,101,202,303,404).",
    )
    _add_common_flags(bench_parser, default_max_tokens=1200)

    return parser


def _format_simulation_text(report: SessionComparisonReport) -> str:
    opp = report.opportunistic
    fix = report.fixed_threshold
    lines = [
        "=== Autonomous Context Compactor: 3-Task Session Comparison ===",
        (
            f"seed={report.seed} | max_tokens={report.max_tokens} | "
            f"hard_cap={report.hard_cap_ratio:.0%} | mode={report.mode}"
        ),
        "",
        f"{'Metric':<34} {'Opportunistic+Guard':>20} {'Fixed-Threshold':>18}",
        "-" * 74,
        (
            f"{'Active Hypothesis Retention':<34} "
            f"{opp.active_hypothesis_retention:>20.2%} {fix.active_hypothesis_retention:>18.2%}"
        ),
        (
            f"{'Preserved Anchor Fidelity':<34} "
            f"{opp.preserved_anchor_fidelity:>20.2%} {fix.preserved_anchor_fidelity:>18.2%}"
        ),
        (
            f"{'Mid-Task Interruptions':<34} "
            f"{opp.mid_task_interruptions:>20d} {fix.mid_task_interruptions:>18d}"
        ),
        (
            f"{'Guard Deferrals (Avoided)':<34} "
            f"{opp.deferred_compactions:>20d} {fix.deferred_compactions:>18d}"
        ),
        (
            f"{'Opportunistic Compactions':<34} "
            f"{opp.opportunistic_compactions:>20d} {fix.opportunistic_compactions:>18d}"
        ),
        (
            f"{'Hard-Cap Fallbacks':<34} "
            f"{opp.hard_cap_fallbacks:>20d} {fix.hard_cap_fallbacks:>18d}"
        ),
        (
            f"{'Tokens Reclaimed':<34} "
            f"{opp.tokens_reclaimed:>20d} {fix.tokens_reclaimed:>18d}"
        ),
        (
            f"{'Peak Window Utilization':<34} "
            f"{opp.peak_window_utilization:>20.2%} {fix.peak_window_utilization:>18.2%}"
        ),
        (
            f"{'Final Window Tokens':<34} "
            f"{opp.final_window_tokens:>20d} {fix.final_window_tokens:>18d}"
        ),
        (
            f"{'Ledger SHA-256 Chain Verified':<34} "
            f"{str(opp.ledger_integrity_verified):>20} {str(fix.ledger_integrity_verified):>18}"
        ),
        "-" * 74,
        (
            f"Summary: hypothesis_retention_gain={report.hypothesis_retention_gain:+.2%}, "
            f"anchor_fidelity_gain={report.anchor_fidelity_gain:+.2%}, "
            f"interruptions_eliminated={report.interruptions_eliminated}"
        ),
    ]
    return "\n".join(lines)


def _format_guard_demo_text(payload: dict[str, Any]) -> str:
    s1 = payload["stage_1_mid_refactor_deferral"]
    s2 = payload["stage_2_post_verification_flush"]
    s3 = payload["stage_3_hard_cap_fallback"]
    lines = [
        "=== PhaseGuard & 85% Safety-Net Fallback Demonstration ===",
        (
            f"max_tokens={payload['max_tokens']} | hard_cap={payload['hard_cap_ratio']:.0%} "
            f"({payload['hard_cap_tokens']} tokens) | mode={payload['mode']}"
        ),
        "",
        (
            f"1. Mid-Refactor Guard: status={s1['status']} | entries={s1['entries_before']}->{s1['entries_after']} "
            f"| blockers={', '.join(s1['blocking_reasons'])}"
        ),
        (
            f"2. Post-Verification Flush: status={s2['status']} ({s2['triggered_by']}) | "
            f"tokens={s2['tokens_before']}->{s2['tokens_after']} (reclaimed={s2['tokens_reclaimed']})"
        ),
        (
            f"3. 85% Hard-Cap Fallback: status={s3['status']} ({s3['triggered_by']}) | "
            f"tokens={s3['tokens_before']}->{s3['tokens_after']} | "
            f"active_hypothesis_retained={s3['active_hypothesis_retained']}"
        ),
        f"Archive Ledger Integrity Verified: {payload['ledger_integrity_verified']} ({payload['ledger_total_entries']} entries)",
    ]
    return "\n".join(lines)


def _format_benchmark_text(payload: dict[str, Any]) -> str:
    agg = payload["aggregate"]
    lines = [
        "=== Multi-Seed 3-Task Compaction Benchmark ===",
        (
            f"runs={agg['runs']} | seeds={','.join(str(s) for s in payload['seeds'])} | "
            f"max_tokens={payload['max_tokens']} | hard_cap={payload['hard_cap_ratio']:.0%} | mode={payload['mode']}"
        ),
        "",
        f"{'Seed':<8} {'Opp Hyp%':>10} {'Fix Hyp%':>10} {'Opp Anc%':>10} {'Fix Anc%':>10} {'Opp Int':>9} {'Fix Int':>9}",
        "-" * 72,
    ]
    for item in payload["per_seed"]:
        opp = item["opportunistic"]
        fix = item["fixed_threshold"]
        lines.append(
            f"{item['seed']:<8d} "
            f"{opp['active_hypothesis_retention']:>10.2%} "
            f"{fix['active_hypothesis_retention']:>10.2%} "
            f"{opp['preserved_anchor_fidelity']:>10.2%} "
            f"{fix['preserved_anchor_fidelity']:>10.2%} "
            f"{opp['mid_task_interruptions']:>9d} "
            f"{fix['mid_task_interruptions']:>9d}"
        )
    lines.extend(
        [
            "-" * 72,
            (
                f"Aggregate Mean Hypothesis Retention: "
                f"opportunistic={agg['mean_opportunistic_hypothesis_retention']:.2%} vs "
                f"fixed={agg['mean_fixed_hypothesis_retention']:.2%} "
                f"(gain={agg['mean_hypothesis_retention_gain']:+.2%})"
            ),
            (
                f"Total Mid-Task Interruptions: "
                f"opportunistic={agg['total_opportunistic_mid_task_interruptions']} vs "
                f"fixed={agg['total_fixed_mid_task_interruptions']} | "
                f"guard_deferrals={agg['total_guard_deferrals']}"
            ),
            f"All Archive Ledgers Verified: {agg['all_ledgers_verified']}",
        ]
    )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entrypoint returning exit code 0 on success and non-zero on invalid usage."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    raw_args = list(sys.argv[1:] if argv is None else argv)

    if not raw_args:
        normalized_args = ["simulate"]
    elif raw_args[0].startswith("-") and raw_args[0] not in ("-h", "--help"):
        normalized_args = ["simulate"] + raw_args
    else:
        normalized_args = raw_args

    parser = build_parser()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            args = parser.parse_args(normalized_args)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return code

    try:
        if args.command == "simulate":
            report = compare_policies(
                seed=args.seed,
                max_tokens=args.max_tokens,
                hard_cap_ratio=args.hard_cap,
                mode=args.mode,
            )
            if args.json:
                print(json.dumps(report.to_dict(), indent=2, sort_keys=True), file=out)
            else:
                print(_format_simulation_text(report), file=out)
            return 0

        if args.command == "demo-guard":
            demo_payload = run_guard_demo(
                max_tokens=args.max_tokens,
                hard_cap_ratio=args.hard_cap,
                mode=args.mode,
            )
            if args.json:
                print(json.dumps(demo_payload, indent=2, sort_keys=True), file=out)
            else:
                print(_format_guard_demo_text(demo_payload), file=out)
            return 0

        if args.command == "benchmark":
            seeds = _parse_seeds_arg(args.seeds)
            bench_payload = run_multi_seed_benchmark(
                seeds=seeds,
                max_tokens=args.max_tokens,
                hard_cap_ratio=args.hard_cap,
                mode=args.mode,
            )
            if args.json:
                print(json.dumps(bench_payload, indent=2, sort_keys=True), file=out)
            else:
                print(_format_benchmark_text(bench_payload), file=out)
            return 0

        print(f"Error: unrecognized command '{args.command}'", file=err)
        return 2
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"Error: {exc}", file=err)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
