"""Tests for PhaseGuard, compact_context tool handler, mid-refactor deferral, and 85% fallback."""

from __future__ import annotations

import json
import math
import unittest

from autonomous_compactor.ledger import AnchorTag, CompactionMode, WorkingWindow
from autonomous_compactor.llm_adapter import DeterministicSummarizer
from autonomous_compactor.policy import CompactionPolicy, PhaseGuard


class TestPhaseGuardAndCompactionPolicy(unittest.TestCase):
    """Verify Evaluation Scenario 1 (mid-refactor guard) and Scenario 3 (85% hard-cap fallback)."""

    def _make_policy(
        self,
        *,
        max_tokens: int = 1000,
        hard_cap_ratio: float = 0.85,
        mode: CompactionMode = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
    ) -> CompactionPolicy:
        window = WorkingWindow(max_tokens=max_tokens, default_tail_entries=2)
        guard = PhaseGuard(initial_phase="refactor")
        return CompactionPolicy(
            window=window,
            guard=guard,
            summarizer=DeterministicSummarizer(),
            hard_cap_ratio=hard_cap_ratio,
            default_mode=mode,
        )

    def test_scenario_1_mid_refactor_guard_defers_until_verified(self) -> None:
        policy = self._make_policy(max_tokens=1000, hard_cap_ratio=0.85)
        policy.append_entry(
            "system",
            "Verify edits before compacting",
            entry_id="sys",
            tokens=30,
            anchors=("system",),
            is_pinned=True,
        )
        policy.append_entry(
            "assistant",
            "HYPOTHESIS H_auth: Race condition during refresh lock release.",
            entry_id="hyp",
            tokens=40,
            hypothesis_id="H_auth",
        )
        policy.guard.begin_edit("auth/token.py", hypothesis_id="H_auth")
        for idx in range(1, 5):
            policy.append_entry(
                "tool",
                f"Intermediate edit diagnostic {idx}",
                entry_id=f"diag-{idx}",
                tokens=110,
                file_path="auth/token.py",
            )

        # At 510/1000 tokens (51% < 85%) with unverified edit open, compaction MUST defer.
        entries_before = policy.window.get_entry_ids()
        tokens_before = policy.window.current_tokens
        self.assertEqual(tokens_before, 510)

        deferred = policy.compact_context(
            reason="Attempt premature compaction mid-refactor",
            keep_anchors=["system", AnchorTag.hypothesis_tag("H_auth")],
        )
        self.assertEqual(deferred.status, "deferred")
        self.assertEqual(deferred.triggered_by, "agent_tool_deferred")
        self.assertEqual(deferred.tokens_reclaimed, 0)
        self.assertEqual(policy.window.current_tokens, tokens_before)
        self.assertEqual(policy.window.get_entry_ids(), entries_before)
        self.assertTrue(any("unverified_edit:auth/token.py" in r for r in deferred.blocking_reasons))
        self.assertIsNotNone(policy.deferred_request)

        # Failed verification keeps transaction blocked and disallows commit.
        failed_tx = policy.guard.record_verification("auth/token.py", passed=False)
        self.assertFalse(failed_tx.verified)
        with self.assertRaises(ValueError):
            policy.guard.commit_transaction("auth/token.py", require_verified=True)

        still_deferred = policy.compact_context(
            reason="Retry compaction while tests still failing",
            keep_anchors=["system"],
        )
        self.assertEqual(still_deferred.status, "deferred")
        self.assertTrue(
            any("failed_verification:auth/token.py" in r for r in still_deferred.blocking_reasons)
        )

        # Passing verification + commit unblocks and flushes queued deferred compaction cleanly.
        committed_tx, flushed = policy.verify_and_commit(
            "auth/token.py",
            passed=True,
            flush_deferred=True,
        )
        self.assertEqual(committed_tx.status, "committed")
        self.assertIsNotNone(flushed)
        assert flushed is not None
        self.assertEqual(flushed.status, "compacted")
        self.assertEqual(flushed.triggered_by, "deferred_flush")
        self.assertFalse(flushed.mid_task_interruption)
        self.assertGreater(flushed.tokens_reclaimed, 150)
        self.assertLess(policy.window.current_tokens, tokens_before)
        self.assertIsNone(policy.deferred_request)

    def test_scenario_1_emergency_override_at_85_percent_preserves_active_hypothesis(self) -> None:
        # Disable auto-append fallback temporarily to test direct compact_context call at >= 85% while mid-edit.
        window = WorkingWindow(max_tokens=1000, default_tail_entries=2)
        guard = PhaseGuard(initial_phase="emergency_refactor")
        policy = CompactionPolicy(
            window=window,
            guard=guard,
            summarizer=DeterministicSummarizer(),
            hard_cap_ratio=0.85,
            enable_auto_hard_cap=False,
        )
        policy.append_entry("system", "System rules", entry_id="sys", tokens=50, anchors=("system",), is_pinned=True)
        policy.append_entry(
            "assistant",
            "HYPOTHESIS H_crit: Buffer cursor off-by-one under chunked encoding.",
            entry_id="hyp-crit",
            tokens=60,
            hypothesis_id="H_crit",
        )
        guard.begin_edit("parser/chunk.py", hypothesis_id="H_crit")
        for idx in range(1, 7):
            policy.append_entry(
                "tool",
                f"Large trace dump {idx}",
                entry_id=f"dump-{idx}",
                tokens=125,
                phase="emergency_refactor",
            )
        # Active tokens = 50 + 60 + 750 = 860 (>= 850 hard cap) while edit is still unverified.
        self.assertEqual(policy.window.current_tokens, 860)
        self.assertTrue(policy.is_hard_cap_breached)

        override = policy.compact_context(
            reason="Emergency compaction requested during 86% spike",
            keep_anchors=["system"],
        )
        self.assertEqual(override.status, "compacted")
        self.assertEqual(override.triggered_by, "emergency_override")
        self.assertTrue(override.mid_task_interruption)
        self.assertLess(policy.window.current_tokens, policy.hard_cap_tokens)
        # Emergency override auto-anchors H_crit even though caller only passed keep_anchors=["system"].
        self.assertTrue(policy.window.has_hypothesis("H_crit"))

    def test_scenario_3_automatic_hard_cap_fallback_without_tool_invocation(self) -> None:
        policy = self._make_policy(max_tokens=1000, hard_cap_ratio=0.85)
        self.assertEqual(policy.hard_cap_tokens, 850)

        policy.append_entry("system", "Pinned rules", entry_id="sys", tokens=40, anchors=("system",), is_pinned=True)
        policy.append_entry("user", "Task goal", entry_id="goal", tokens=40, anchors=("goal",), is_pinned=True)
        policy.append_entry(
            "assistant",
            "HYPOTHESIS H_leak: Socket descriptor remains open on TLS handshake timeout.",
            entry_id="hyp-tls",
            tokens=50,
            hypothesis_id="H_leak",
        )
        policy.guard.begin_edit("net/tls.py", hypothesis_id="H_leak")

        # Append four 175-token chunks -> 130 + 700 = 830 tokens (83.0% < 85%), zero compactions yet.
        for idx in range(1, 5):
            _, fallback = policy.append_entry(
                "tool",
                f"Handshake packet trace {idx}",
                entry_id=f"pkt-{idx}",
                tokens=175,
            )
            self.assertIsNone(fallback)
        self.assertEqual(policy.window.current_tokens, 830)
        self.assertEqual(len(policy.history()), 0)

        # Next 50-token entry crosses 880/1000 (88% >= 85%) WITHOUT calling compact_context.
        _, fallback = policy.append_entry(
            "tool",
            "Handshake packet trace 5 pushing window past 85% budget",
            entry_id="pkt-5",
            tokens=50,
        )
        self.assertIsNotNone(fallback)
        assert fallback is not None
        self.assertEqual(fallback.status, "compacted")
        self.assertEqual(fallback.triggered_by, "hard_cap_fallback")
        self.assertEqual(fallback.tokens_before, 880)
        self.assertLess(fallback.tokens_after, 850)
        self.assertEqual(policy.window.current_tokens, fallback.tokens_after)
        self.assertTrue(policy.window.has_hypothesis("H_leak"))
        self.assertTrue(policy.window.ledger.verify_integrity())

    def test_pending_tool_plan_blocks_compaction_until_plan_completes(self) -> None:
        policy = self._make_policy(max_tokens=800, hard_cap_ratio=0.85)
        policy.append_entry("system", "System", entry_id="sys", tokens=25, anchors=("system",), is_pinned=True)
        for idx in range(1, 5):
            policy.append_entry("tool", f"Step output {idx}", entry_id=f"st-{idx}", tokens=70)

        plan = policy.guard.register_pending_tool_plan(
            "plan-refactor-1",
            steps=["grep_usages", "apply_patch", "run_tests"],
            description="3-step coordinated rename",
            hypothesis_id="H_plan",
        )
        self.assertEqual(len(plan.remaining_steps), 3)

        res_deferred = policy.compact_context(reason="Mid-plan compaction", keep_anchors=["system"])
        self.assertEqual(res_deferred.status, "deferred")
        self.assertTrue(any("pending_tool_plan:plan-refactor-1" in r for r in res_deferred.blocking_reasons))

        rem1 = policy.guard.advance_tool_plan("plan-refactor-1")
        self.assertIsNotNone(rem1)
        assert rem1 is not None
        self.assertEqual(len(rem1.remaining_steps), 2)
        self.assertTrue(policy.guard.has_blockers())

        policy.guard.complete_tool_plan("plan-refactor-1")
        self.assertFalse(policy.guard.has_blockers())

        flushed = policy.on_phase_transition("post_plan_phase", flush_deferred=True)
        self.assertIsNotNone(flushed)
        assert flushed is not None
        self.assertEqual(flushed.status, "compacted")
        self.assertEqual(flushed.triggered_by, "deferred_flush")

    def test_tool_schema_and_handle_tool_call_validation(self) -> None:
        policy = self._make_policy(max_tokens=500)
        schema = policy.get_tool_schema()
        self.assertEqual(schema["function"]["name"], "compact_context")
        # Mutating returned schema copy must not mutate global schema.
        schema["function"]["name"] = "corrupted_name"
        self.assertEqual(policy.get_tool_schema()["function"]["name"], "compact_context")

        policy.append_entry("system", "Sys", entry_id="s1", tokens=20, anchors=("system",), is_pinned=True)
        policy.append_entry("tool", "Old log 1", entry_id="l1", tokens=90)
        policy.append_entry("tool", "Old log 2", entry_id="l2", tokens=90)
        policy.append_entry("assistant", "Latest reply", entry_id="a1", tokens=30)

        json_args = json.dumps(
            {
                "reason": "Completed initial scan",
                "keep_anchors": ["system"],
                "mode": "sliding_window_anchors",
            }
        )
        res = policy.handle_tool_call("compact_context", json_args)
        self.assertEqual(res.status, "compacted")
        self.assertEqual(res.mode, CompactionMode.SLIDING_WINDOW_ANCHORS)
        self.assertGreater(res.tokens_reclaimed, 0)

        with self.assertRaises(ValueError):
            policy.handle_tool_call("unknown_tool", {"reason": "x", "keep_anchors": []})
        with self.assertRaises(ValueError):
            policy.handle_tool_call("compact_context", "{invalid json")
        with self.assertRaises(ValueError):
            policy.handle_tool_call(
                "compact_context",
                {"reason": "x", "keep_anchors": [], "unexpected_field": 123},
            )
        with self.assertRaises(ValueError):
            policy.handle_tool_call("compact_context", {"reason": "only_reason"})

    def test_abort_transaction_clears_blocker_and_allows_compaction(self) -> None:
        policy = self._make_policy(max_tokens=600)
        policy.append_entry("system", "Sys", entry_id="s1", tokens=25, anchors=("system",), is_pinned=True)
        policy.append_entry("tool", "Dump 1", entry_id="d1", tokens=100)
        policy.append_entry("tool", "Dump 2", entry_id="d2", tokens=100)
        policy.append_entry("tool", "Dump 3", entry_id="d3", tokens=100)
        policy.append_entry("assistant", "Tail", entry_id="t1", tokens=30)

        policy.guard.begin_edit("scratch_module.py", hypothesis_id="H_abort")
        deferred = policy.compact_context(reason="Blocked by open edit", keep_anchors=["system"])
        self.assertEqual(deferred.status, "deferred")

        aborted = policy.guard.abort_transaction("scratch_module.py")
        self.assertEqual(aborted.status, "aborted")
        self.assertFalse(policy.guard.has_blockers())

        flushed = policy.flush_deferred_compaction()
        self.assertIsNotNone(flushed)
        assert flushed is not None
        self.assertEqual(flushed.status, "compacted")
        self.assertGreater(flushed.tokens_reclaimed, 50)

    def test_tiny_eviction_near_hard_cap_never_crosses_hard_cap(self) -> None:
        window = WorkingWindow(max_tokens=100, default_tail_entries=1)
        policy = CompactionPolicy(
            window=window,
            summarizer=DeterministicSummarizer(),
            hard_cap_ratio=0.85,
            default_mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
        )
        policy.append_entry("system", "Sys", entry_id="sys", tokens=42, anchors=("system",), is_pinned=True)
        policy.append_entry("tool", "ok", entry_id="tiny", tokens=2)
        policy.append_entry("assistant", "Tail", entry_id="tail", tokens=40)
        self.assertEqual(window.current_tokens, 84)

        res = policy.compact_context(
            reason="Compact 2-token span at 84/100 below 85% cap",
            keep_anchors=["system"],
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
        )
        self.assertEqual(res.status, "compacted")
        self.assertLessEqual(res.tokens_after, 84)
        self.assertLess(window.current_tokens, policy.hard_cap_tokens)

    def test_long_160_char_file_path_and_whitespace_hypothesis_message(self) -> None:
        policy = self._make_policy(max_tokens=300, hard_cap_ratio=0.85)
        long_path = (
            "services/authentication/providers/oauth2/federation/enterprise/"
            "tenants/rotations/handlers/middleware/token_exchange_session_validator_impl.py"
        )
        self.assertGreater(len(long_path), 135)
        bounded_tag = AnchorTag.file_tag(long_path)
        self.assertLessEqual(len(bounded_tag), 128)

        # Whitespace message with hypothesis_id must succeed without ValueError.
        ws_entry, _ = policy.append_entry("assistant", "   ", entry_id="ws-hyp", tokens=10, hypothesis_id="H_ws")
        self.assertEqual(ws_entry.hypothesis_id, "H_ws")
        self.assertIn("H_ws", policy.guard.active_hypotheses())

        policy.guard.begin_edit(long_path, hypothesis_id="H_long")
        policy.append_entry(
            "assistant",
            "Investigating deep nested path",
            entry_id="long-hyp",
            tokens=25,
            hypothesis_id="H_long",
            file_path=long_path,
        )
        # Push across 85% hard cap (255/300) to trigger emergency_anchors() with the 160-char path.
        _, fallback = policy.append_entry("tool", "Large dump 1", entry_id="ld-1", tokens=120, file_path=long_path)
        self.assertIsNone(fallback)
        _, fallback = policy.append_entry("tool", "Large dump 2", entry_id="ld-2", tokens=115, file_path=long_path)
        self.assertIsNotNone(fallback)
        assert fallback is not None
        self.assertEqual(fallback.triggered_by, "hard_cap_fallback")
        self.assertLess(policy.window.current_tokens, policy.hard_cap_tokens)
        self.assertTrue(policy.window.has_hypothesis("H_long"))

    def test_queued_deferred_anchors_survive_subsequent_hard_cap_fallback_and_emergency_override(self) -> None:
        policy = self._make_policy(max_tokens=400, hard_cap_ratio=0.85)
        policy.append_entry("system", "Sys", entry_id="sys", tokens=20, anchors=("system",), is_pinned=True)
        policy.append_entry(
            "assistant",
            "Prior task architectural decision",
            entry_id="dec-1",
            tokens=30,
            anchors=("decision:task_1",),
        )
        policy.append_entry("tool", "Noise 1", entry_id="n1", tokens=70)
        policy.append_entry("assistant", "Active H2", entry_id="h2", tokens=25, hypothesis_id="H2")
        policy.guard.begin_edit("db/pool.py", hypothesis_id="H2")

        deferred = policy.compact_context(
            reason="Attempt mid-edit compaction keeping decision:task_1",
            keep_anchors=["system", "decision:task_1", "hypothesis:H2"],
        )
        self.assertEqual(deferred.status, "deferred")
        self.assertIsNotNone(policy.deferred_request)

        # Now trigger 85% hard_cap_fallback (>= 340 tokens) with unanchored tool dumps.
        policy.append_entry("tool", "Noise 2", entry_id="n2", tokens=100)
        _, fallback = policy.append_entry("tool", "Noise 3", entry_id="n3", tokens=110)
        self.assertIsNotNone(fallback)
        assert fallback is not None
        self.assertEqual(fallback.triggered_by, "hard_cap_fallback")
        self.assertTrue(policy.window.has_anchor("decision:task_1"))
        self.assertTrue(policy.window.has_hypothesis("H2"))
        self.assertIsNone(policy.deferred_request)

    def test_custom_token_estimator_parity_and_max_tokens_single_compaction_append(self) -> None:
        # Custom estimator: 2 tokens per character (min 1).
        custom_win = WorkingWindow(
            max_tokens=100,
            default_tail_entries=1,
            token_estimator=lambda text: max(1, len(text) * 2),
        )
        raw_entry = custom_win.append("user", "abcd", entry_id="raw-1")
        self.assertEqual(raw_entry.tokens, 8)

        custom_policy = CompactionPolicy(
            window=custom_win,
            summarizer=DeterministicSummarizer(),
            hard_cap_ratio=0.85,
        )
        pol_entry, _ = custom_policy.append_entry("assistant", "abcde", entry_id="pol-1")
        self.assertEqual(pol_entry.tokens, 10)

        # Appending a max_tokens-sized entry over pinned entries runs exactly ONE fallback compaction.
        max_win = WorkingWindow(max_tokens=100, default_tail_entries=1)
        max_pol = CompactionPolicy(
            window=max_win,
            summarizer=DeterministicSummarizer(),
            hard_cap_ratio=0.85,
        )
        max_pol.append_entry("system", "Pinned header", entry_id="pin", tokens=20, anchors=("system",), is_pinned=True)
        big_entry, fb = max_pol.append_entry("tool", "Full-budget payload", entry_id="full-100", tokens=100)
        self.assertEqual(big_entry.tokens, 100)
        self.assertIsNotNone(fb)
        self.assertEqual(len(max_pol.history()), 1)
        self.assertEqual(max_win.current_tokens, 100)
        self.assertEqual(max_win.get_entry_ids(), ("full-100",))
        self.assertLessEqual(max_pol.peak_window_utilization, 1.0)

    def test_invalid_hard_cap_ratios_rejected(self) -> None:
        window = WorkingWindow(max_tokens=500)
        for bad_ratio in (0.0, -0.5, 1.01, 2.0, float("nan"), float("inf"), float("-inf"), True, False, "0.85"):
            with self.assertRaises(ValueError):
                CompactionPolicy(window=window, hard_cap_ratio=bad_ratio)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            CompactionPolicy(window=window, hard_cap_ratio=0.60, target_utilization_ratio=0.75)
        with self.assertRaises(ValueError):
            CompactionPolicy(window=window, hard_cap_ratio=0.05, target_utilization_ratio=0.90)
        with self.assertRaises(ValueError):
            CompactionPolicy(window=window, hard_cap_ratio=0.04, target_utilization_ratio=0.04)


if __name__ == "__main__":
    unittest.main()
