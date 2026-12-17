"""Offline benchmark harness for autonomous-context-compactor practical use cases.

Measures real wall-clock latency via time.perf_counter() and isolated peak
allocation memory via tracemalloc (outside the timed loop), comparing each
guarded compaction workflow against a symmetric baseline on identical pre-built
workloads plus multi-scale audit workload profiling.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import platform
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence, TextIO

from autonomous_compactor.ledger import CompactionMode, validate_positive_int
from use_cases import (
    COMPLIANCE_AUDIT_SLUG,
    INCIDENT_TRIAGE_SLUG,
    SCHEMA_MIGRATION_SLUG,
    build_audit_workload,
    build_incident_scenario,
    build_migration_scenario,
    run_audit_strategy_only,
    run_incident_triage_policy_only,
    run_migration_policy_only,
)
from use_cases._common import validate_budget_window, validate_seed

DEFAULT_RUNS = 20
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 1200
DEFAULT_HARD_CAP = 0.85
_WARMUP_RUNS = 2


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sample list")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def benchmark_callable(
    fn: Callable[[], dict[str, Any]],
    *,
    runs: int,
    sanity_check: Callable[[dict[str, Any]], None],
    warmup_runs: int = _WARMUP_RUNS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure latency (perf_counter) and isolated peak memory (tracemalloc) for fn."""
    validated_runs = validate_positive_int(runs, "runs")
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError("warmup_runs must be a non-negative integer")

    # Warmup outside timing loop.
    last_result: dict[str, Any] | None = None
    for _ in range(warmup_runs):
        last_result = fn()
        sanity_check(last_result)

    # Timed latency pass (tracemalloc disabled so allocation tracking never skews latency).
    samples_ms: list[float] = []
    for _ in range(validated_runs):
        t0 = time.perf_counter()
        res = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sanity_check(res)
        samples_ms.append(elapsed_ms)
        last_result = res

    samples_ms.sort()
    mean_ms = sum(samples_ms) / len(samples_ms)
    p50_ms = _percentile(samples_ms, 50.0)
    p95_ms = max(p50_ms, _percentile(samples_ms, 95.0))
    ops_per_sec = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0

    # Isolated memory pass via tracemalloc (delta above pre-call baseline so pre-existing
    # process allocations never skew peak_memory_kb if tracemalloc is already active).
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base_current, _ = tracemalloc.get_traced_memory()
        mem_res = fn()
        _, peak_after = tracemalloc.get_traced_memory()
        sanity_check(mem_res)
    finally:
        if not was_tracing:
            tracemalloc.stop()

    peak_bytes = max(0, peak_after - base_current)
    peak_memory_kb = peak_bytes / 1024.0
    assert last_result is not None

    perf = {
        "runs": validated_runs,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": round(peak_memory_kb, 2),
    }
    return perf, copy.deepcopy(last_result)


def _check_incident_result(res: dict[str, Any]) -> None:
    if not res["forensic_audit"]["ledger_integrity_verified"]:
        raise RuntimeError("Incident triage benchmark failed ledger integrity verification")
    if not res["within_max_tokens_budget"]:
        raise RuntimeError("Incident triage benchmark violated max_tokens prompt budget")
    if res["telemetry"]["tokens_reclaimed"] <= 0:
        raise RuntimeError("Incident triage benchmark reclaimed zero tokens")


def _check_migration_result(res: dict[str, Any]) -> None:
    if not res["ledger_integrity_verified"]:
        raise RuntimeError("Schema migration benchmark failed ledger integrity verification")
    if not res["within_max_tokens_budget"]:
        raise RuntimeError("Schema migration benchmark violated max_tokens prompt budget")
    if res["telemetry"]["tokens_reclaimed"] <= 0:
        raise RuntimeError("Schema migration benchmark reclaimed zero tokens")


def _check_audit_result(res: dict[str, Any]) -> None:
    if not res["archive_replay"]["ledger_integrity_verified"]:
        raise RuntimeError("Compliance audit benchmark failed ledger integrity verification")
    if not res["within_max_tokens_budget"]:
        raise RuntimeError("Compliance audit benchmark violated max_tokens prompt budget")
    if res["adapter_live_calls"] != 0:
        raise RuntimeError("Compliance audit benchmark unexpectedly made live network calls")
    if res["telemetry"]["tokens_reclaimed"] <= 0:
        raise RuntimeError("Compliance audit benchmark reclaimed zero tokens")


def run_benchmarks(
    *,
    runs: int = DEFAULT_RUNS,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    hard_cap_ratio: float = DEFAULT_HARD_CAP,
) -> dict[str, Any]:
    """Run all offline use-case benchmarks with symmetric baselines and scaling profiles."""
    validated_runs = validate_positive_int(runs, "runs")
    if validated_runs > 1000:
        raise ValueError(f"runs must be <= 1000 for offline interactive benchmarking, got {validated_runs}")
    validate_seed(seed)
    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)

    # Pre-build all deterministic fixtures OUTSIDE timed loops.
    incident_scenario = build_incident_scenario(seed=seed, max_tokens=validated_max)
    migration_scenario = build_migration_scenario(seed=seed, max_tokens=validated_max)
    audit_workloads = {
        mc: build_audit_workload(seed=seed, module_count=mc, max_tokens=validated_max)
        for mc in (4, 8, 12)
    }

    # 1. Production Incident War-Room Triage: guarded opportunistic vs fixed-threshold baseline.
    inc_sol_perf, inc_sol_res = benchmark_callable(
        lambda: run_incident_triage_policy_only(
            policy_kind="opportunistic_guarded",
            scenario=incident_scenario,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
        ),
        runs=validated_runs,
        sanity_check=_check_incident_result,
    )
    inc_base_perf, inc_base_res = benchmark_callable(
        lambda: run_incident_triage_policy_only(
            policy_kind="fixed_threshold",
            scenario=incident_scenario,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
        ),
        runs=validated_runs,
        sanity_check=_check_incident_result,
    )
    inc_bench = {
        "slug": INCIDENT_TRIAGE_SLUG,
        **inc_sol_perf,
        "baseline": {"name": "fixed_threshold", **inc_base_perf},
        "quality_metrics": {
            "guarded_hypothesis_retention": inc_sol_res["telemetry"]["active_hypothesis_retention"],
            "baseline_hypothesis_retention": inc_base_res["telemetry"]["active_hypothesis_retention"],
            "hypothesis_retention_gain": round(
                inc_sol_res["telemetry"]["active_hypothesis_retention"]
                - inc_base_res["telemetry"]["active_hypothesis_retention"],
                6,
            ),
            "guarded_anchor_fidelity": inc_sol_res["telemetry"]["preserved_anchor_fidelity"],
            "baseline_anchor_fidelity": inc_base_res["telemetry"]["preserved_anchor_fidelity"],
            "guarded_hypothesis_retained_after_burst": inc_sol_res["hypothesis_retained_after_burst"],
            "baseline_hypothesis_retained_after_burst": inc_base_res["hypothesis_retained_after_burst"],
            "guarded_remediation_edit_retained_after_burst": inc_sol_res["remediation_edit_retained_after_burst"],
            "baseline_remediation_edit_retained_after_burst": inc_base_res["remediation_edit_retained_after_burst"],
            "guarded_deferrals": inc_sol_res["telemetry"]["deferred_compactions"],
            "guarded_tokens_reclaimed": inc_sol_res["telemetry"]["tokens_reclaimed"],
            "baseline_tokens_reclaimed": inc_base_res["telemetry"]["tokens_reclaimed"],
            "forensic_recovery_rate": inc_sol_res["forensic_audit"]["evicted_recovery_rate"],
            "ledger_integrity_verified": (
                inc_sol_res["forensic_audit"]["ledger_integrity_verified"]
                and inc_base_res["forensic_audit"]["ledger_integrity_verified"]
            ),
        },
    }

    # 2. Schema Migration Rollback: phase-guarded vs unguarded eager compaction baseline.
    mig_sol_perf, mig_sol_res = benchmark_callable(
        lambda: run_migration_policy_only(
            enable_phase_guard=True,
            scenario=migration_scenario,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
        ),
        runs=validated_runs,
        sanity_check=_check_migration_result,
    )
    mig_base_perf, mig_base_res = benchmark_callable(
        lambda: run_migration_policy_only(
            enable_phase_guard=False,
            scenario=migration_scenario,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
        ),
        runs=validated_runs,
        sanity_check=_check_migration_result,
    )
    mig_bench = {
        "slug": SCHEMA_MIGRATION_SLUG,
        **mig_sol_perf,
        "baseline": {"name": "unguarded_eager", **mig_base_perf},
        "quality_metrics": {
            "guarded_rollback_context_retention": mig_sol_res["rollback_context_retention"],
            "unguarded_rollback_context_retention": mig_base_res["rollback_context_retention"],
            "rollback_context_retention_gain": round(
                mig_sol_res["rollback_context_retention"] - mig_base_res["rollback_context_retention"],
                6,
            ),
            "guarded_mid_migration_interruptions": mig_sol_res["telemetry"]["mid_task_interruptions"],
            "unguarded_mid_migration_interruptions": mig_base_res["telemetry"]["mid_task_interruptions"],
            "interruptions_eliminated": (
                mig_base_res["telemetry"]["mid_task_interruptions"]
                - mig_sol_res["telemetry"]["mid_task_interruptions"]
            ),
            "guarded_deferrals": mig_sol_res["telemetry"]["deferred_compactions"],
            "partial_commit_premature_flushes": mig_sol_res["partial_commit_premature_flushes"],
            "final_commit_flushed_deferred": mig_sol_res["final_commit_flushed_deferred"],
            "guarded_tokens_reclaimed": mig_sol_res["telemetry"]["tokens_reclaimed"],
            "ledger_integrity_verified": (
                mig_sol_res["ledger_integrity_verified"] and mig_base_res["ledger_integrity_verified"]
            ),
        },
    }

    # 3. Long-Horizon Compliance Audit Pipeline: summary vs sliding vs fixed + multi-scale (4, 8, 12).
    audit_default_workload = audit_workloads[8]
    aud_sum_perf, aud_sum_res = benchmark_callable(
        lambda: run_audit_strategy_only(
            strategy=CompactionMode.SUMMARY_BLOCK_REPLACEMENT.value,
            workload=audit_default_workload,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
        ),
        runs=validated_runs,
        sanity_check=_check_audit_result,
    )
    aud_sl_perf, aud_sl_res = benchmark_callable(
        lambda: run_audit_strategy_only(
            strategy=CompactionMode.SLIDING_WINDOW_ANCHORS.value,
            workload=audit_default_workload,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
        ),
        runs=validated_runs,
        sanity_check=_check_audit_result,
    )
    aud_fix_perf, aud_fix_res = benchmark_callable(
        lambda: run_audit_strategy_only(
            strategy="fixed_threshold",
            workload=audit_default_workload,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
        ),
        runs=validated_runs,
        sanity_check=_check_audit_result,
    )

    scale_runs = max(1, min(validated_runs, 10))
    scaling_profile: list[dict[str, Any]] = []
    for mc in (4, 8, 12):
        if mc == 8:
            # Reuse the primary 8-module measurements so top-level and scaling tables are 100% consistent.
            sc_sum_perf = aud_sum_perf
            sc_sum_res = aud_sum_res
            sc_fix_perf = aud_fix_perf
            sc_fix_res = aud_fix_res
            row_runs = validated_runs
        else:
            wl = audit_workloads[mc]
            sc_sum_perf, sc_sum_res = benchmark_callable(
                lambda wl=wl: run_audit_strategy_only(
                    strategy=CompactionMode.SUMMARY_BLOCK_REPLACEMENT.value,
                    workload=wl,
                    max_tokens=validated_max,
                    hard_cap_ratio=validated_ratio,
                ),
                runs=scale_runs,
                sanity_check=_check_audit_result,
            )
            sc_fix_perf, sc_fix_res = benchmark_callable(
                lambda wl=wl: run_audit_strategy_only(
                    strategy="fixed_threshold",
                    workload=wl,
                    max_tokens=validated_max,
                    hard_cap_ratio=validated_ratio,
                ),
                runs=scale_runs,
                sanity_check=_check_audit_result,
            )
            row_runs = scale_runs
        scaling_profile.append(
            {
                "module_count": mc,
                "runs": row_runs,
                "context_expansion_factor": sc_sum_res["context_expansion_factor"],
                "mean_ms": sc_sum_perf["mean_ms"],
                "p50_ms": sc_sum_perf["p50_ms"],
                "p95_ms": sc_sum_perf["p95_ms"],
                "ops_per_sec": sc_sum_perf["ops_per_sec"],
                "peak_memory_kb": sc_sum_perf["peak_memory_kb"],
                "baseline_mean_ms": sc_fix_perf["mean_ms"],
                "baseline_p50_ms": sc_fix_perf["p50_ms"],
                "baseline_p95_ms": sc_fix_perf["p95_ms"],
                "baseline_peak_memory_kb": sc_fix_perf["peak_memory_kb"],
                "summary_finding_recall": sc_sum_res["final_finding_recall"],
                "fixed_finding_recall": sc_fix_res["final_finding_recall"],
                "summary_interruptions": sc_sum_res["telemetry"]["mid_task_interruptions"],
                "fixed_interruptions": sc_fix_res["telemetry"]["mid_task_interruptions"],
                "tokens_reclaimed": sc_sum_res["telemetry"]["tokens_reclaimed"],
            }
        )

    aud_bench = {
        "slug": COMPLIANCE_AUDIT_SLUG,
        **aud_sum_perf,
        "sliding_window_variant": {"name": "sliding_window_anchors", **aud_sl_perf},
        "baseline": {"name": "fixed_threshold", **aud_fix_perf},
        "scaling_profile": scaling_profile,
        "quality_metrics": {
            "module_count": 8,
            "context_expansion_factor": aud_sum_res["context_expansion_factor"],
            "summary_mode_finding_recall": aud_sum_res["final_finding_recall"],
            "sliding_mode_finding_recall": aud_sl_res["final_finding_recall"],
            "fixed_baseline_finding_recall": aud_fix_res["final_finding_recall"],
            "finding_recall_gain_vs_fixed": round(
                aud_sum_res["final_finding_recall"] - aud_fix_res["final_finding_recall"], 6
            ),
            "summary_mode_interruptions": aud_sum_res["telemetry"]["mid_task_interruptions"],
            "fixed_baseline_interruptions": aud_fix_res["telemetry"]["mid_task_interruptions"],
            "interruptions_eliminated_vs_fixed": (
                aud_fix_res["telemetry"]["mid_task_interruptions"]
                - aud_sum_res["telemetry"]["mid_task_interruptions"]
            ),
            "summary_mode_tokens_reclaimed": aud_sum_res["telemetry"]["tokens_reclaimed"],
            "sliding_mode_tokens_reclaimed": aud_sl_res["telemetry"]["tokens_reclaimed"],
            "archive_evicted_recovery_rate": aud_sum_res["archive_replay"]["evicted_recovery_rate"],
            "ledger_integrity_verified": (
                aud_sum_res["archive_replay"]["ledger_integrity_verified"]
                and aud_sl_res["archive_replay"]["ledger_integrity_verified"]
                and aud_fix_res["archive_replay"]["ledger_integrity_verified"]
            ),
        },
    }

    return copy.deepcopy(
        {
            "seed": seed,
            "runs": validated_runs,
            "max_tokens": validated_max,
            "hard_cap_ratio": validated_ratio,
            "environment": {
                "python_version": platform.python_version(),
                "platform": platform.system(),
            },
            "benchmarks": [inc_bench, mig_bench, aud_bench],
        }
    )


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for python -m benchmarks.bench_use_cases."""
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline latency, peak memory, baseline, and scaling benchmarks.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Timed iterations per benchmark (default: {DEFAULT_RUNS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic workload seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Active window token budget (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--hard-cap",
        type=float,
        default=DEFAULT_HARD_CAP,
        help=f"Safety-net hard-cap ratio in (0, 1] (default: {DEFAULT_HARD_CAP}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    return parser


def _format_text(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    lines = [
        "=== Autonomous Context Compactor: Offline Use-Case Benchmarks ===",
        (
            f"seed={payload['seed']} | runs={payload['runs']} | "
            f"max_tokens={payload['max_tokens']} | hard_cap={payload['hard_cap_ratio']:.0%} | "
            f"python={env['python_version']} ({env['platform']})"
        ),
        "",
        (
            f"{'Use Case':<28} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} "
            f"{'Ops/s':>9} {'Peak(KB)':>10} {'Base(ms)':>9}"
        ),
        "-" * 89,
    ]
    for item in payload["benchmarks"]:
        base = item["baseline"]
        lines.append(
            f"{item['slug']:<28} "
            f"{item['mean_ms']:>9.3f} "
            f"{item['p50_ms']:>9.3f} "
            f"{item['p95_ms']:>9.3f} "
            f"{item['ops_per_sec']:>9.1f} "
            f"{item['peak_memory_kb']:>10.1f} "
            f"{base['mean_ms']:>9.3f}"
        )

    audit_entry = payload["benchmarks"][2]
    sl_var = audit_entry["sliding_window_variant"]
    lines.append(
        f"{'  (audit sliding_anchors)':<28} "
        f"{sl_var['mean_ms']:>9.3f} "
        f"{sl_var['p50_ms']:>9.3f} "
        f"{sl_var['p95_ms']:>9.3f} "
        f"{sl_var['ops_per_sec']:>9.1f} "
        f"{sl_var['peak_memory_kb']:>10.1f} "
        f"{audit_entry['baseline']['mean_ms']:>9.3f}"
    )

    lines.append("")
    lines.append("Audit Pipeline Scaling Profile (summary_block_replacement vs fixed_threshold):")
    lines.append(
        f"{'Modules':<8} {'Exp':>6} {'Mean(ms)':>9} {'P95(ms)':>9} {'Peak(KB)':>9} "
        f"{'Base(ms)':>9} {'Base(KB)':>9} {'SumRec':>8} {'FixRec':>8} {'FixInt':>7}"
    )
    lines.append("-" * 92)
    for row in audit_entry["scaling_profile"]:
        lines.append(
            f"{row['module_count']:<8d} "
            f"{row['context_expansion_factor']:>5.2f}x "
            f"{row['mean_ms']:>9.3f} "
            f"{row['p95_ms']:>9.3f} "
            f"{row['peak_memory_kb']:>9.1f} "
            f"{row['baseline_mean_ms']:>9.3f} "
            f"{row['baseline_peak_memory_kb']:>9.1f} "
            f"{row['summary_finding_recall']:>8.2%} "
            f"{row['fixed_finding_recall']:>8.2%} "
            f"{row['fixed_interruptions']:>7d}"
        )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entrypoint for offline use-case benchmarks."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    raw_args = list(sys.argv[1:] if argv is None else argv)

    parser = build_parser()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            args = parser.parse_args(raw_args)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1

    try:
        payload = run_benchmarks(
            runs=args.runs,
            seed=args.seed,
            max_tokens=args.max_tokens,
            hard_cap_ratio=args.hard_cap,
        )
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True), file=out)
        else:
            print(_format_text(payload), file=out)
        return 0
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"Error: {exc}", file=err)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
