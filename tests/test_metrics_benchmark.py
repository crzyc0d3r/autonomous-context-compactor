"""Tests for CompactionTelemetry and 3-task opportunistic vs fixed-threshold benchmark."""

from __future__ import annotations

import unittest

from autonomous_compactor.cli import run_multi_seed_benchmark
from autonomous_compactor.ledger import CompactionMode
from autonomous_compactor.metrics import (
    CompactionTelemetry,
    compare_policies,
    run_simulated_session,
)


class TestMetricsAndThreeTaskBenchmark(unittest.TestCase):
    """Verify Evaluation Scenario 2 (opportunistic vs fixed-threshold across 3-task session)."""

    def test_scenario_2_opportunistic_outperforms_fixed_threshold_both_modes(self) -> None:
        for mode in (
            CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            CompactionMode.SLIDING_WINDOW_ANCHORS,
        ):
            report = compare_policies(
                seed=42,
                max_tokens=1200,
                hard_cap_ratio=0.85,
                mode=mode,
            )
            opp = report.opportunistic
            fix = report.fixed_threshold

            # Opportunistic policy retains 100% of active hypotheses and avoids mid-task interruptions.
            self.assertEqual(opp.active_hypothesis_retention, 1.0)
            self.assertEqual(opp.preserved_anchor_fidelity, 1.0)
            self.assertEqual(opp.mid_task_interruptions, 0)
            self.assertGreaterEqual(opp.deferred_compactions, 3)
            self.assertEqual(opp.opportunistic_compactions, 3)

            # Fixed-threshold fires mid-task and loses active debugging hypotheses.
            self.assertLess(fix.active_hypothesis_retention, opp.active_hypothesis_retention)
            self.assertLess(fix.preserved_anchor_fidelity, opp.preserved_anchor_fidelity)
            self.assertGreater(fix.mid_task_interruptions, opp.mid_task_interruptions)
            self.assertGreater(report.hypothesis_retention_gain, 0.30)
            self.assertGreater(report.interruptions_eliminated, 0)

            # Opportunistic telemetry reports requested mode; fixed_threshold reports actual sliding_window_anchors mode.
            self.assertEqual(opp.mode, mode.value)
            self.assertEqual(fix.mode, CompactionMode.SLIDING_WINDOW_ANCHORS.value)

            # All ratios lie strictly in [0.0, 1.0] and ledgers pass cryptographic chain checks.
            for telemetry in (opp, fix):
                self.assertGreaterEqual(telemetry.compression_ratio, 0.0)
                self.assertLessEqual(telemetry.compression_ratio, 1.0)
                self.assertGreaterEqual(telemetry.peak_window_utilization, 0.0)
                self.assertLessEqual(telemetry.peak_window_utilization, 1.0)
                self.assertGreater(telemetry.tokens_reclaimed, 0)
                self.assertTrue(telemetry.ledger_integrity_verified)

    def test_multi_seed_benchmark_consistency_and_determinism(self) -> None:
        seeds = [1, 7, 42, 99, 256]
        run_a = run_multi_seed_benchmark(seeds=seeds, max_tokens=1200, hard_cap_ratio=0.85)
        run_b = run_multi_seed_benchmark(seeds=seeds, max_tokens=1200, hard_cap_ratio=0.85)
        self.assertEqual(run_a, run_b)

        agg = run_a["aggregate"]
        self.assertEqual(agg["runs"], 5)
        self.assertEqual(agg["mean_opportunistic_hypothesis_retention"], 1.0)
        self.assertLess(agg["mean_fixed_hypothesis_retention"], 0.60)
        self.assertEqual(agg["total_opportunistic_mid_task_interruptions"], 0)
        self.assertGreaterEqual(agg["total_fixed_mid_task_interruptions"], 5)
        self.assertTrue(agg["all_ledgers_verified"])

    def test_simulated_session_parameter_validation(self) -> None:
        with self.assertRaises(ValueError):
            run_simulated_session(policy_kind="unknown_policy")
        with self.assertRaises(ValueError):
            run_simulated_session(max_tokens=50)
        with self.assertRaises(ValueError):
            run_simulated_session(seed=True)  # type: ignore[arg-type]

    def test_telemetry_dataclass_rejects_out_of_range_ratios(self) -> None:
        with self.assertRaises(ValueError):
            CompactionTelemetry(
                policy_name="invalid",
                max_tokens=1000,
                hard_cap_ratio=0.85,
                mode="summary_block_replacement",
                total_entries_ingested=10,
                total_tokens_ingested=500,
                final_window_tokens=200,
                tokens_reclaimed=300,
                compression_ratio=1.25,
                peak_window_utilization=0.5,
                compaction_count=1,
                opportunistic_compactions=1,
                hard_cap_fallbacks=0,
                deferred_compactions=0,
                mid_task_interruptions=0,
                mid_task_interruptions_avoided=0,
                preserved_anchor_fidelity=1.0,
                active_hypothesis_retention=1.0,
                hypothesis_checks_passed=2,
                hypothesis_checks_total=2,
                anchor_checks_passed=2,
                anchor_checks_total=2,
                ledger_integrity_verified=True,
            )


if __name__ == "__main__":
    unittest.main()
