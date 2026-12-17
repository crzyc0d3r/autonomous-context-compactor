"""Comprehensive unit tests for practical use cases and offline benchmark harness."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
import unittest

from autonomous_compactor.ledger import CompactionMode
from benchmarks.bench_use_cases import (
    benchmark_callable,
    main as bench_main,
    run_benchmarks,
)
from use_cases import (
    COMPLIANCE_AUDIT_SLUG,
    INCIDENT_TRIAGE_SLUG,
    SCHEMA_MIGRATION_SLUG,
    USE_CASE_SPECS,
    build_audit_workload,
    build_incident_scenario,
    build_migration_scenario,
    list_use_cases,
    run_all_use_cases,
    run_audit_strategy_only,
    run_compliance_audit_pipeline,
    run_incident_triage,
    run_incident_triage_policy_only,
    run_migration_policy_only,
    run_schema_migration_rollback,
    run_use_case,
)
from use_cases._common import clone_result


class TestIncidentWarroomTriageUseCase(unittest.TestCase):
    """End-to-end quantitative, baseline, and validation tests for Use Case 1."""

    def test_end_to_end_guarded_vs_fixed_baseline_both_modes(self) -> None:
        for mode in (
            CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            CompactionMode.SLIDING_WINDOW_ANCHORS,
        ):
            out = run_incident_triage(seed=42, max_tokens=1200, hard_cap_ratio=0.85, mode=mode)
            self.assertEqual(out["slug"], INCIDENT_TRIAGE_SLUG)
            metrics = out["metrics"]
            guarded = out["result"]["guarded"]
            baseline = out["result"]["baseline"]

            # Guarded policy triggers autonomous boundary compactions, mid-remediation deferral,
            # emergency 85% burst recovery with active hypothesis AND open edit preserved, and lossless archive.
            self.assertEqual(metrics["guarded_hypothesis_retention"], 1.0)
            self.assertEqual(metrics["guarded_anchor_fidelity"], 1.0)
            self.assertTrue(metrics["guarded_hypothesis_retained_after_burst"])
            self.assertTrue(metrics["guarded_remediation_edit_retained_after_burst"])
            self.assertTrue(guarded["remediation_edit_retained_after_burst"])
            self.assertGreaterEqual(metrics["guarded_deferrals"], 1)
            self.assertGreaterEqual(metrics["guarded_opportunistic_compactions"], 2)
            self.assertGreaterEqual(metrics["guarded_burst_fallbacks"], 1)
            self.assertGreater(metrics["guarded_tokens_reclaimed"], 500)
            self.assertGreater(metrics["guarded_compression_ratio"], 0.3)
            self.assertTrue(metrics["ledger_integrity_verified"])
            self.assertTrue(metrics["within_max_tokens_budget"])
            self.assertTrue(guarded["triage_boundary_compacted"])
            self.assertTrue(guarded["handoff_compacted"])
            self.assertTrue(guarded["refute_decision_retained_after_burst"])
            self.assertEqual(guarded["telemetry"]["mode"], mode.value)
            if mode == CompactionMode.SUMMARY_BLOCK_REPLACEMENT:
                self.assertGreaterEqual(guarded["summary_blocks_created"], 2)
                self.assertEqual(metrics["guarded_summary_blocks_created"], guarded["summary_blocks_created"])
            else:
                self.assertEqual(guarded["summary_blocks_created"], 0)
                self.assertEqual(metrics["guarded_summary_blocks_created"], 0)

            # Both edit and pending tool plan blockers must appear during mid-remediation deferral.
            blockers = guarded["mid_remediation_deferral_blockers"]
            self.assertTrue(any("unverified_edit:infra/redis_pool.yaml" in b for b in blockers))
            self.assertTrue(any("pending_tool_plan:plan-redis-canary-drain" in b for b in blockers))

            # Forensic archive audit proves 100% lossless recovery of evicted telemetry.
            audit = guarded["forensic_audit"]
            self.assertTrue(audit["ledger_integrity_verified"])
            self.assertGreater(audit["evicted_entries_count"], 5)
            self.assertEqual(audit["evicted_entries_recovered"], audit["evicted_entries_count"])
            self.assertEqual(audit["evicted_recovery_rate"], 1.0)
            self.assertGreaterEqual(audit["archived_hypothesis_entries"], 1)
            self.assertGreaterEqual(audit["archived_refute_decision_entries"], 1)

            # Symmetric fixed-threshold baseline loses active hypothesis, open edit, and triage anchor during burst.
            self.assertIsNotNone(baseline)
            self.assertFalse(metrics["baseline_hypothesis_retained_after_burst"])
            self.assertFalse(metrics["baseline_remediation_edit_retained_after_burst"])
            self.assertFalse(baseline["remediation_edit_retained_after_burst"])
            self.assertLess(
                metrics["baseline_hypothesis_retention"],
                metrics["guarded_hypothesis_retention"],
            )
            self.assertLess(
                metrics["baseline_anchor_fidelity"],
                metrics["guarded_anchor_fidelity"],
            )
            self.assertGreater(metrics["hypothesis_retention_gain"], 0.5)
            self.assertGreater(metrics["anchor_fidelity_gain"], 0.1)
            self.assertTrue(baseline["forensic_audit"]["ledger_integrity_verified"])

    def test_generator_inputs_do_not_exhaust_across_dual_pass_and_copy_isolation(self) -> None:
        base_scenario = build_incident_scenario(seed=19, max_tokens=1200)
        # Pass generators for triage_logs, remediation_logs, burst_logs, and plan_steps.
        gen_scenario = dict(base_scenario)
        gen_scenario["triage_logs"] = (item for item in base_scenario["triage_logs"])
        gen_scenario["remediation_logs"] = (item for item in base_scenario["remediation_logs"])
        gen_scenario["burst_logs"] = (item for item in base_scenario["burst_logs"])
        gen_scenario["plan_steps"] = (step for step in base_scenario["plan_steps"])

        res_gen = run_incident_triage(seed=19, max_tokens=1200, scenario=gen_scenario)
        res_ref = run_incident_triage(seed=19, max_tokens=1200, scenario=base_scenario)
        self.assertEqual(res_gen, res_ref)

        # Mutate nested structures in caller scenario and returned outputs; verify zero state leakage.
        snapshot_before = json.dumps(base_scenario, sort_keys=True)
        res_ref["metrics"]["guarded_hypothesis_retention"] = -999.0
        res_ref["result"]["guarded"]["mid_remediation_deferral_blockers"].append("CORRUPTED")
        res_ref["result"]["guarded"]["forensic_audit"]["ledger_integrity_verified"] = False

        self.assertEqual(json.dumps(base_scenario, sort_keys=True), snapshot_before)
        res_clean = run_incident_triage(seed=19, max_tokens=1200, scenario=base_scenario)
        self.assertEqual(res_clean["metrics"]["guarded_hypothesis_retention"], 1.0)
        self.assertNotIn("CORRUPTED", res_clean["result"]["guarded"]["mid_remediation_deferral_blockers"])
        self.assertTrue(res_clean["result"]["guarded"]["forensic_audit"]["ledger_integrity_verified"])

        # Mutating caller scenario AFTER building a second call must not retroactively alter prior result.
        base_scenario["triage_logs"][0]["metadata"]["tags"].append("MUTATED_TAG")
        base_scenario["plan_steps"].append("mutated_step")
        self.assertEqual(res_clean["metrics"]["guarded_hypothesis_retention"], 1.0)

    def test_strict_validation_rejects_invalid_and_unhashable_inputs(self) -> None:
        for bad_seed in (True, False, 1.5, "42", None):
            with self.assertRaises(ValueError):
                run_incident_triage(seed=bad_seed)  # type: ignore[arg-type]

        for bad_budget in (0, -50, 100, 199, True, False, 1200.5, "1200"):
            with self.assertRaises(ValueError):
                run_incident_triage(max_tokens=bad_budget)  # type: ignore[arg-type]

        for bad_cap in (0.0, -0.2, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.85", 0.05):
            with self.assertRaises(ValueError):
                run_incident_triage(hard_cap_ratio=bad_cap)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            run_incident_triage(mode="invalid_mode")
        with self.assertRaises(ValueError):
            run_incident_triage(run_baseline="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_incident_triage_policy_only(policy_kind="unknown", scenario=build_incident_scenario())
        with self.assertRaises(ValueError):
            build_incident_scenario(burst_chunks=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_incident_scenario(burst_chunks=1)

        # Malformed, duplicate, whitespace, empty-generator, unhashable, and non-JSON metadata checks.
        bad_dup = build_incident_scenario()
        bad_dup["triage_logs"][1]["entry_id"] = bad_dup["triage_logs"][0]["entry_id"]
        with self.assertRaises(ValueError):
            run_incident_triage(scenario=bad_dup)

        bad_empty_gen = build_incident_scenario()
        bad_empty_gen["burst_logs"] = (x for x in [])
        with self.assertRaises(ValueError):
            run_incident_triage(scenario=bad_empty_gen)

        bad_unhashable = build_incident_scenario()
        bad_unhashable["plan_steps"] = [["unhashable_list"], "step2"]
        with self.assertRaises(ValueError):
            run_incident_triage(scenario=bad_unhashable)

        bad_meta = build_incident_scenario()
        bad_meta["triage_logs"][0]["metadata"] = {"non_json": {1, 2, 3}}
        with self.assertRaises(ValueError):
            run_incident_triage(scenario=bad_meta)

        bad_nan_meta = build_incident_scenario()
        bad_nan_meta["triage_logs"][0]["metadata"] = {"latency": float("nan")}
        with self.assertRaises(ValueError):
            run_incident_triage(scenario=bad_nan_meta)

        bad_ws = build_incident_scenario()
        bad_ws["incident_id"] = "   "
        with self.assertRaises(ValueError):
            run_incident_triage(scenario=bad_ws)

        # Hypothesis ID prefix-bound check: 117 chars valid (11 + 117 = 128), 118 chars rejected.
        ok_hyp = build_incident_scenario()
        ok_hyp["active_hypothesis"]["id"] = "H" * 117
        ok_res = run_incident_triage(scenario=ok_hyp, run_baseline=False)
        self.assertTrue(ok_res["metrics"]["ledger_integrity_verified"])

        too_long_hyp = build_incident_scenario()
        too_long_hyp["active_hypothesis"]["id"] = "H" * 118
        with self.assertRaises(ValueError):
            run_incident_triage(scenario=too_long_hyp)


class TestSchemaMigrationRollbackUseCase(unittest.TestCase):
    """End-to-end transactional rollback, deferral, and validation tests for Use Case 2."""

    def test_end_to_end_rollback_deferral_and_unguarded_comparison(self) -> None:
        for mode in (
            CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            CompactionMode.SLIDING_WINDOW_ANCHORS,
        ):
            out = run_schema_migration_rollback(seed=42, max_tokens=1200, hard_cap_ratio=0.85, mode=mode)
            self.assertEqual(out["slug"], SCHEMA_MIGRATION_SLUG)
            metrics = out["metrics"]
            guarded = out["result"]["guarded"]
            unguarded = out["result"]["unguarded_baseline"]

            # PhaseGuard defers mid-migration across 3 open files, failed verification, abort,
            # and partial commits, then flushes cleanly on final commit.
            self.assertEqual(guarded["mid_migration_request_status"], "deferred")
            self.assertEqual(guarded["failed_verification_status"], "open")
            self.assertTrue(guarded["failed_verification_blocker_seen"])
            self.assertTrue(metrics["premature_commit_blocked"])
            self.assertEqual(metrics["partial_commit_premature_flushes"], 0)
            self.assertTrue(metrics["final_commit_flushed_deferred"])
            self.assertEqual(metrics["aborted_transactions_recorded"], 1)
            self.assertEqual(metrics["committed_transactions_recorded"], 3)
            self.assertEqual(metrics["guarded_rollback_context_retention"], 1.0)
            self.assertEqual(metrics["guarded_hypothesis_retention"], 1.0)
            self.assertEqual(metrics["guarded_anchor_fidelity"], 1.0)
            self.assertEqual(metrics["guarded_mid_migration_interruptions"], 0)
            self.assertGreaterEqual(metrics["guarded_deferrals"], 2)
            self.assertGreater(metrics["guarded_tokens_reclaimed"], 100)
            self.assertTrue(metrics["ledger_integrity_verified"])
            self.assertTrue(metrics["within_max_tokens_budget"])
            self.assertEqual(guarded["telemetry"]["mode"], mode.value)
            if mode == CompactionMode.SUMMARY_BLOCK_REPLACEMENT:
                self.assertGreaterEqual(guarded["summary_blocks_created"], 1)
                self.assertEqual(metrics["guarded_summary_blocks_created"], guarded["summary_blocks_created"])
            else:
                self.assertEqual(guarded["summary_blocks_created"], 0)
                self.assertEqual(metrics["guarded_summary_blocks_created"], 0)

            # Unguarded eager compaction interrupts mid-migration and discards rollback & sibling-file context.
            self.assertIsNotNone(unguarded)
            self.assertEqual(unguarded["mid_migration_request_status"], "compacted")
            self.assertEqual(metrics["unguarded_rollback_context_retention"], 0.0)
            self.assertEqual(metrics["unguarded_hypothesis_retention"], 0.0)
            self.assertLess(metrics["unguarded_anchor_fidelity"], metrics["guarded_anchor_fidelity"])
            self.assertGreaterEqual(metrics["unguarded_mid_migration_interruptions"], 1)
            self.assertEqual(metrics["rollback_context_retention_gain"], 1.0)
            self.assertGreaterEqual(metrics["interruptions_eliminated"], 1)
            self.assertTrue(unguarded["ledger_integrity_verified"])

    def test_generator_input_and_nested_defensive_copy_isolation(self) -> None:
        scenario = build_migration_scenario(seed=11, max_tokens=1200)
        gen_scenario = dict(scenario)
        gen_scenario["files"] = (f for f in scenario["files"])
        gen_scenario["pre_failure_chunks"] = (ch for ch in scenario["pre_failure_chunks"])

        res_gen = run_schema_migration_rollback(seed=11, max_tokens=1200, scenario=gen_scenario)
        res_ref = run_schema_migration_rollback(seed=11, max_tokens=1200, scenario=scenario)
        self.assertEqual(res_gen, res_ref)

        # Mutate returned lists/dicts and verify input scenario and fresh calls remain intact.
        res_ref["result"]["files"].append("hacked.sql")
        res_ref["metrics"]["guarded_rollback_context_retention"] = 0.0
        self.assertNotIn("hacked.sql", scenario["files"])
        fresh = run_schema_migration_rollback(seed=11, max_tokens=1200, scenario=scenario)
        self.assertEqual(fresh["metrics"]["guarded_rollback_context_retention"], 1.0)
        self.assertEqual(fresh["result"]["files"], scenario["files"])

    def test_strict_validation_rejects_malformed_migration_scenarios(self) -> None:
        with self.assertRaises(ValueError):
            build_migration_scenario(diagnostic_chunks=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_migration_scenario(diagnostic_chunks=1)
        with self.assertRaises(ValueError):
            run_migration_policy_only(enable_phase_guard=1, scenario=build_migration_scenario())  # type: ignore[arg-type]

        bad_failing = build_migration_scenario()
        bad_failing["failing_file"] = "nonexistent/file.py"
        with self.assertRaises(ValueError):
            run_schema_migration_rollback(scenario=bad_failing)

        bad_too_few_files = build_migration_scenario()
        bad_too_few_files["files"] = ["a.sql", "b.py"]
        with self.assertRaises(ValueError):
            run_schema_migration_rollback(scenario=bad_too_few_files)

        bad_dup_norm = build_migration_scenario()
        bad_dup_norm["files"] = ["db/a.sql", "db\\a.sql", "c.py"]
        with self.assertRaises(ValueError):
            run_schema_migration_rollback(scenario=bad_dup_norm)

        bad_unhashable = build_migration_scenario()
        bad_unhashable["files"] = [["bad"], "models/invoice.py", "services/billing_sync.py"]
        with self.assertRaises(ValueError):
            run_schema_migration_rollback(scenario=bad_unhashable)

        bad_hyp_len = build_migration_scenario()
        bad_hyp_len["hypothesis_id"] = "M" * 118
        with self.assertRaises(ValueError):
            run_schema_migration_rollback(scenario=bad_hyp_len)


class TestComplianceAuditPipelineUseCase(unittest.TestCase):
    """End-to-end multi-strategy, scaling, ledger-replay, and validation tests for Use Case 3."""

    def test_end_to_end_three_strategies_and_cryptographic_replay(self) -> None:
        out = run_compliance_audit_pipeline(seed=42, module_count=8, max_tokens=1200, hard_cap_ratio=0.85)
        self.assertEqual(out["slug"], COMPLIANCE_AUDIT_SLUG)
        metrics = out["metrics"]
        sum_res = out["result"]["summary_block_replacement"]
        sl_res = out["result"]["sliding_window_anchors"]
        fix_res = out["result"]["fixed_threshold_baseline"]

        # Multi-window expansion (> 3x max_tokens) with zero live network calls.
        self.assertEqual(metrics["module_count"], 8)
        self.assertGreater(metrics["context_expansion_factor"], 2.8)
        self.assertEqual(metrics["adapter_live_calls"], 0)
        self.assertEqual(sum_res["adapter_active_provider"], "offline")
        self.assertEqual(sum_res["adapter_triggered_compactions"], 8)
        self.assertEqual(sl_res["adapter_triggered_compactions"], 8)

        # Summary mode creates summary blocks; sliding mode does not; both achieve 100% finding recall.
        self.assertEqual(metrics["summary_mode_blocks_created"], 8)
        self.assertEqual(sl_res["summary_blocks_created"], 0)
        self.assertEqual(metrics["summary_mode_finding_recall"], 1.0)
        self.assertEqual(metrics["sliding_mode_finding_recall"], 1.0)
        self.assertEqual(metrics["summary_mode_anchor_fidelity"], 1.0)
        self.assertEqual(metrics["sliding_mode_anchor_fidelity"], 1.0)
        self.assertEqual(metrics["summary_mode_interruptions"], 0)
        self.assertEqual(sl_res["telemetry"]["mid_task_interruptions"], 0)
        self.assertGreater(metrics["summary_mode_tokens_reclaimed"], 2500)
        self.assertGreater(metrics["sliding_mode_tokens_reclaimed"], metrics["summary_mode_tokens_reclaimed"])
        self.assertTrue(metrics["within_max_tokens_budget"])

        # Fixed-threshold baseline drops findings and suffers mid-module interruptions.
        self.assertLess(metrics["fixed_baseline_finding_recall"], 0.5)
        self.assertGreater(metrics["finding_recall_gain_vs_fixed"], 0.5)
        self.assertGreaterEqual(metrics["fixed_baseline_interruptions"], 2)
        self.assertGreaterEqual(metrics["interruptions_eliminated_vs_fixed"], 2)

        # Full SHA-256 ledger range and evicted-entry replay verification across all 3 runs.
        for res_item in (sum_res, sl_res, fix_res):
            rep = res_item["archive_replay"]
            self.assertTrue(rep["ledger_integrity_verified"])
            self.assertTrue(rep["monotonic_seq_verified"])
            self.assertEqual(rep["evicted_recovery_rate"], 1.0)
            self.assertGreater(rep["unique_evicted_entries"], 10)
            self.assertEqual(rep["archived_findings_retrievable"], 8)

    def test_scaling_across_4_8_12_modules_and_generator_workload(self) -> None:
        expansions: list[float] = []
        for mc in (4, 8, 12):
            out = run_compliance_audit_pipeline(seed=7, module_count=mc, max_tokens=1200)
            m = out["metrics"]
            expansions.append(m["context_expansion_factor"])
            self.assertEqual(m["summary_mode_finding_recall"], 1.0)
            self.assertEqual(m["sliding_mode_finding_recall"], 1.0)
            self.assertLess(m["fixed_baseline_finding_recall"], 1.0)
            self.assertTrue(m["ledger_integrity_verified"])
            self.assertTrue(m["within_max_tokens_budget"])
        self.assertLess(expansions[0], expansions[1])
        self.assertLess(expansions[1], expansions[2])

        # Generator modules input works identically across all 3 strategy passes.
        wl = build_audit_workload(seed=9, module_count=4, max_tokens=1200)
        gen_wl = dict(wl)
        gen_wl["modules"] = (m for m in wl["modules"])
        self.assertEqual(
            run_compliance_audit_pipeline(seed=9, workload=gen_wl),
            run_compliance_audit_pipeline(seed=9, workload=wl),
        )

    def test_strict_validation_rejects_bad_audit_inputs(self) -> None:
        for bad_mc in (0, 1, -3, 25, True, False, 4.5, "8"):
            with self.assertRaises(ValueError):
                build_audit_workload(module_count=bad_mc)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            run_audit_strategy_only(strategy="unknown_mode", workload=build_audit_workload())

        dup_mod = build_audit_workload(module_count=4)
        dup_mod["modules"][1]["module_name"] = dup_mod["modules"][0]["module_name"]
        with self.assertRaises(ValueError):
            run_compliance_audit_pipeline(workload=dup_mod)

        dup_chunk = build_audit_workload(module_count=4)
        dup_chunk["modules"][1]["scan_chunks"][0]["chunk_id"] = dup_chunk["modules"][0]["scan_chunks"][0]["chunk_id"]
        with self.assertRaises(ValueError):
            run_compliance_audit_pipeline(workload=dup_chunk)

        unhashable_anchor = build_audit_workload(module_count=4)
        unhashable_anchor["modules"][0]["finding_anchor"] = {"bad": "dict"}
        with self.assertRaises(ValueError):
            run_compliance_audit_pipeline(workload=unhashable_anchor)

        # Invalid module_count must still be rejected even when an explicit workload is passed.
        valid_wl = build_audit_workload(module_count=4)
        with self.assertRaises(ValueError):
            run_compliance_audit_pipeline(module_count=-999, workload=valid_wl)

        too_long_hyp = build_audit_workload(module_count=4)
        too_long_hyp["modules"][0]["hypothesis_id"] = "A" * 118
        with self.assertRaises(ValueError):
            run_compliance_audit_pipeline(workload=too_long_hyp)


class TestUseCaseRegistryCLIDeterminismAndBenchmarks(unittest.TestCase):
    """Verify package registry, copy isolation, CLI behavior, PYTHONHASHSEED determinism, and benchmarks."""

    def test_registry_and_clone_result_defensive_copy(self) -> None:
        listed = list_use_cases()
        self.assertEqual(len(listed), 3)
        self.assertEqual(
            [item["slug"] for item in listed],
            [INCIDENT_TRIAGE_SLUG, SCHEMA_MIGRATION_SLUG, COMPLIANCE_AUDIT_SLUG],
        )
        # Mutating returned registry copy must never mutate USE_CASE_SPECS.
        listed[0]["slug"] = "mutated_slug"
        listed.clear()
        self.assertEqual(USE_CASE_SPECS[0]["slug"], INCIDENT_TRIAGE_SLUG)
        self.assertEqual(len(list_use_cases()), 3)

        # Direct deep-copy check for clone_result helper.
        nested = {"a": [1, {"b": [2, 3]}]}
        cloned = clone_result(nested)
        cloned["a"][1]["b"].append(99)
        self.assertEqual(nested["a"][1]["b"], [2, 3])

        with self.assertRaises(ValueError):
            run_use_case("nonexistent_slug")
        with self.assertRaises(ValueError):
            run_use_case("   ")

    def test_use_cases_cli_json_text_ascii_and_error_handling(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            env.pop(key, None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"

        # 1. Cross-process PYTHONHASHSEED determinism for python -B -m use_cases --json
        outputs: list[str] = []
        for hseed in ("1", "42"):
            run_env = dict(env)
            run_env["PYTHONHASHSEED"] = hseed
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "use_cases", "--json"],
                cwd=str(repo_root),
                env=run_env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout)

        self.assertEqual(outputs[0], outputs[1])
        parsed = json.loads(outputs[0])
        self.assertIn("use_cases", parsed)
        self.assertEqual(len(parsed["use_cases"]), 3)
        self.assertEqual(
            [u["slug"] for u in parsed["use_cases"]],
            [INCIDENT_TRIAGE_SLUG, SCHEMA_MIGRATION_SLUG, COMPLIANCE_AUDIT_SLUG],
        )

        # 2. Plain text output is strictly cp437/ASCII-safe.
        proc_txt = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        proc_txt.stdout.encode("cp437")
        self.assertIn(INCIDENT_TRIAGE_SLUG, proc_txt.stdout)
        self.assertIn(SCHEMA_MIGRATION_SLUG, proc_txt.stdout)
        self.assertIn(COMPLIANCE_AUDIT_SLUG, proc_txt.stdout)

        # 3. Single use-case selection and invalid CLI flag exit code.
        proc_one = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--use-case", SCHEMA_MIGRATION_SLUG, "--json"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        one_data = json.loads(proc_one.stdout)
        self.assertEqual([u["slug"] for u in one_data["use_cases"]], [SCHEMA_MIGRATION_SLUG])

        bad_proc = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--max-tokens", "50"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertNotEqual(bad_proc.stderr.strip(), "")

        # Direct run_all_use_cases matches CLI JSON payload.
        self.assertEqual(run_all_use_cases(seed=42), parsed)

    def test_benchmark_harness_cli_schema_determinism_and_validation(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            env.pop(key, None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"

        # 1. Cross-process PYTHONHASHSEED invariance of deterministic quality_metrics + schema checks.
        decoded_runs: list[dict] = []
        for hseed in ("1", "42"):
            run_env = dict(env)
            run_env["PYTHONHASHSEED"] = hseed
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "3", "--seed", "42", "--json"],
                cwd=str(repo_root),
                env=run_env,
                capture_output=True,
                text=True,
                check=True,
            )
            decoded_runs.append(json.loads(proc.stdout))

        self.assertEqual(len(decoded_runs[0]["benchmarks"]), 3)
        for idx, expected_slug in enumerate(
            (INCIDENT_TRIAGE_SLUG, SCHEMA_MIGRATION_SLUG, COMPLIANCE_AUDIT_SLUG)
        ):
            b0 = decoded_runs[0]["benchmarks"][idx]
            b1 = decoded_runs[1]["benchmarks"][idx]
            self.assertEqual(b0["slug"], expected_slug)
            self.assertEqual(b0["runs"], 3)
            self.assertEqual(b0["quality_metrics"], b1["quality_metrics"])

            for section in (b0, b0["baseline"]):
                for field in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                    val = section[field]
                    self.assertIsInstance(val, (int, float))
                    self.assertTrue(math.isfinite(val))
                    self.assertGreater(val, 0.0)
                self.assertGreaterEqual(section["p95_ms"], section["p50_ms"])

        # Verify scaling profile covers 4, 8, 12 modules with symmetric baseline timings
        # and consistent 8-module reuse matching top-level compliance_audit_pipeline.
        aud_top = decoded_runs[0]["benchmarks"][2]
        scaling = aud_top["scaling_profile"]
        self.assertEqual([row["module_count"] for row in scaling], [4, 8, 12])
        for row in scaling:
            self.assertGreater(row["mean_ms"], 0.0)
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])
            self.assertGreater(row["baseline_mean_ms"], 0.0)
            self.assertGreaterEqual(row["baseline_p95_ms"], row["baseline_p50_ms"])
            self.assertGreater(row["baseline_peak_memory_kb"], 0.0)
            self.assertEqual(row["summary_finding_recall"], 1.0)
            self.assertLess(row["fixed_finding_recall"], 1.0)
        self.assertEqual(scaling[1]["mean_ms"], aud_top["mean_ms"])
        self.assertEqual(scaling[1]["p95_ms"], aud_top["p95_ms"])
        self.assertEqual(scaling[1]["peak_memory_kb"], aud_top["peak_memory_kb"])
        self.assertEqual(scaling[1]["baseline_mean_ms"], aud_top["baseline"]["mean_ms"])

        # Verify tracemalloc delta isolation when tracemalloc is already active with pre-allocated ballast.
        mig_sc = build_migration_scenario(seed=42, max_tokens=1200)
        tracemalloc.start()
        try:
            ballast = bytearray(512 * 1024)
            perf_traced, _ = benchmark_callable(
                lambda: run_migration_policy_only(enable_phase_guard=True, scenario=mig_sc),
                runs=2,
                sanity_check=lambda r: None,
                warmup_runs=1,
            )
            self.assertGreater(len(ballast), 0)
        finally:
            tracemalloc.stop()
        self.assertLess(perf_traced["peak_memory_kb"], 250.0)

        # 2. Single-run boundary (--runs 1) and ASCII-safe plain text output.
        out_txt = io.StringIO()
        err_txt = io.StringIO()
        rc_txt = bench_main(["--runs", "1", "--seed", "7"], stdout=out_txt, stderr=err_txt)
        self.assertEqual(rc_txt, 0)
        out_txt.getvalue().encode("cp437")
        self.assertIn(INCIDENT_TRIAGE_SLUG, out_txt.getvalue())
        self.assertIn("sliding_anchors", out_txt.getvalue())

        # 3. Invalid benchmark arguments return non-zero exit code / raise ValueError.
        for bad_argv in (["--runs", "0"], ["--runs", "-5"], ["--hard-cap", "0.0"], ["--max-tokens", "50"]):
            err_buf = io.StringIO()
            rc_bad = bench_main(bad_argv, stdout=io.StringIO(), stderr=err_buf)
            self.assertNotEqual(rc_bad, 0)
            self.assertNotEqual(err_buf.getvalue().strip(), "")

        with self.assertRaises(ValueError):
            run_benchmarks(runs=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_benchmarks(seed=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            benchmark_callable(lambda: {}, runs=0, sanity_check=lambda r: None)


if __name__ == "__main__":
    unittest.main()
