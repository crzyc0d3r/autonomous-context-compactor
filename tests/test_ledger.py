"""Tests for ImmutableArchiveLedger, ContextEntry, WorkingWindow, and dual compaction modes."""

from __future__ import annotations

import unittest

from autonomous_compactor.ledger import (
    AnchorTag,
    ArchivedRecord,
    CompactionMode,
    ContextEntry,
    ImmutableArchiveLedger,
    WorkingWindow,
    estimate_tokens,
)
from autonomous_compactor.llm_adapter import DeterministicSummarizer


class TestImmutableArchiveLedgerAndWindow(unittest.TestCase):
    """Verify hash-chain ledger integrity, defensive copying, validation, and dual compaction modes."""

    def test_append_retrieval_and_hash_chain_integrity(self) -> None:
        ledger = ImmutableArchiveLedger()
        self.assertEqual(ledger.size, 0)
        self.assertEqual(ledger.tip_digest, "0" * 64)

        e1 = ContextEntry(
            entry_id="e-1",
            seq=ledger.allocate_seq(),
            role="system",
            content="System instructions",
            tokens=12,
            phase="init",
            anchors=("system",),
            is_pinned=True,
            metadata={"nested": {"tags": ["alpha", "beta"]}},
        )
        e2 = ContextEntry(
            entry_id="e-2",
            seq=ledger.allocate_seq(),
            role="assistant",
            content="Root cause hypothesis on lock contention",
            tokens=18,
            phase="debug",
            hypothesis_id="H1",
        )
        rec1 = ledger.append(e1)
        rec2 = ledger.append(e2)

        self.assertEqual(ledger.size, 2)
        self.assertEqual(rec1.prev_chain_digest, "0" * 64)
        self.assertEqual(rec2.prev_chain_digest, rec1.chain_digest)
        self.assertNotEqual(rec1.chain_digest, rec2.chain_digest)
        self.assertTrue(ledger.verify_integrity())

        fetched = ledger.get_by_id("e-2")
        self.assertEqual(fetched.hypothesis_id, "H1")
        self.assertIn("hypothesis", fetched.anchors)
        self.assertIn("hypothesis:H1", fetched.anchors)

        by_anchor = ledger.query_by_anchor("hypothesis:H1")
        self.assertEqual([item.entry_id for item in by_anchor], ["e-2"])

        by_hyp = ledger.query_by_hypothesis("H1")
        self.assertEqual([item.entry_id for item in by_hyp], ["e-2"])

        by_range = ledger.query_by_range(1, 2)
        self.assertEqual([item.entry_id for item in by_range], ["e-1", "e-2"])

    def test_ledger_tamper_detection(self) -> None:
        ledger = ImmutableArchiveLedger()
        window = WorkingWindow(max_tokens=200, ledger=ledger)
        window.append("user", "First message", entry_id="m1", tokens=10)
        window.append("assistant", "Second message", entry_id="m2", tokens=15)
        self.assertTrue(ledger.verify_integrity())

        # Simulate low-level corruption of an internal record's chain digest.
        corrupted = ArchivedRecord(
            ledger_index=1,
            entry=ledger._records[1].entry,
            content_digest=ledger._records[1].content_digest,
            prev_chain_digest=ledger._records[1].prev_chain_digest,
            chain_digest="f" * 64,
        )
        ledger._records[1] = corrupted
        self.assertFalse(ledger.verify_integrity())

    def test_defensive_copies_prevent_internal_state_mutation(self) -> None:
        ledger = ImmutableArchiveLedger()
        window = WorkingWindow(max_tokens=300, ledger=ledger)
        original_meta = {"files": ["a.py", "b.py"], "counts": {"edits": 1}}
        returned_entry = window.append(
            "assistant",
            "Inspecting files",
            entry_id="mut-1",
            tokens=20,
            metadata=original_meta,
        )

        # Mutating caller's input dictionary after append must not affect ledger or window.
        original_meta["files"].append("corrupted_input.py")
        original_meta["counts"]["edits"] = 999

        # Mutating returned entry's metadata must not affect ledger or window.
        returned_entry.metadata["files"].append("corrupted_return.py")
        returned_entry.metadata["injected"] = True

        # Mutating returned lists and prompt exports must not affect internal storage.
        active_list = window.get_entries()
        active_list[0].metadata["counts"]["edits"] = -1
        active_list.clear()

        ledger_list = ledger.list_entries()
        ledger_list[0].metadata["files"].clear()
        ledger_list.clear()

        prompt_msgs = window.to_prompt_messages()
        prompt_msgs[0]["anchors"].append("hacked_anchor")
        prompt_msgs.clear()

        self.assertEqual(window.entry_count, 1)
        self.assertEqual(ledger.size, 1)
        clean_window_entry = window.get_entries()[0]
        clean_ledger_entry = ledger.get_by_id("mut-1")
        self.assertEqual(clean_window_entry.metadata, {"files": ["a.py", "b.py"], "counts": {"edits": 1}})
        self.assertEqual(clean_ledger_entry.metadata, {"files": ["a.py", "b.py"], "counts": {"edits": 1}})
        self.assertTrue(ledger.verify_integrity())

    def test_strict_validation_rejects_invalid_budgets_types_and_duplicates(self) -> None:
        for invalid_budget in (0, -1, -500, True, False, 12.5, "100", None):
            with self.assertRaises(ValueError):
                WorkingWindow(max_tokens=invalid_budget)  # type: ignore[arg-type]

        window = WorkingWindow(max_tokens=100)
        for bad_tokens in (-1, -50, True, False, 3.14, "10"):
            with self.assertRaises(ValueError):
                window.append("user", "text", tokens=bad_tokens)  # type: ignore[arg-type]

        # Single entry larger than max_tokens is rejected.
        with self.assertRaises(ValueError):
            window.append("tool", "huge payload", tokens=101)

        # Duplicate entry IDs are rejected.
        window.append("user", "hello", entry_id="dup-1", tokens=10)
        with self.assertRaises(ValueError):
            window.append("assistant", "world", entry_id="dup-1", tokens=10)

        # Empty reason, bare string keep_anchors, malformed anchor tags, and invalid mode rejected.
        with self.assertRaises(ValueError):
            window.compact(reason="   ", keep_anchors=["system"])
        with self.assertRaises(ValueError):
            window.compact(reason="valid", keep_anchors="system")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            window.compact(reason="valid", keep_anchors=["bad anchor with spaces"])
        with self.assertRaises(ValueError):
            window.compact(reason="valid", keep_anchors=[""])
        with self.assertRaises(ValueError):
            window.compact(reason="valid", keep_anchors=[], mode="nonexistent_mode")

        # Non-monotonic sequence numbers rejected directly by ledger.
        raw_ledger = ImmutableArchiveLedger()
        raw_ledger.append(ContextEntry(entry_id="s1", seq=5, role="user", content="a", tokens=1))
        with self.assertRaises(ValueError):
            raw_ledger.append(ContextEntry(entry_id="s2", seq=5, role="user", content="b", tokens=1))
        with self.assertRaises(ValueError):
            raw_ledger.query_by_range(5, 3)

    def test_unknown_anchors_soft_warning_and_strict_rejection(self) -> None:
        window = WorkingWindow(max_tokens=300, default_tail_entries=1)
        window.append("system", "sys", entry_id="e1", tokens=20, anchors=("system",), is_pinned=True)
        window.append("tool", "log 1", entry_id="e2", tokens=40)
        window.append("tool", "log 2", entry_id="e3", tokens=40)

        with self.assertRaises(ValueError):
            window.compact(
                reason="strict check",
                keep_anchors=["system", "unknown_tag_xyz"],
                strict_anchors=True,
            )

        outcome = window.compact(
            reason="soft check",
            keep_anchors=["system", "unknown_tag_xyz"],
            mode=CompactionMode.SLIDING_WINDOW_ANCHORS,
            strict_anchors=False,
        )
        self.assertEqual(outcome.unmatched_anchors, ("unknown_tag_xyz",))
        self.assertTrue(any("unknown_tag_xyz" in w for w in outcome.warnings))

    def test_dual_compaction_modes_preserve_anchors_and_lossless_archive(self) -> None:
        # Mode 1: sliding_window_anchors
        ledger_sw = ImmutableArchiveLedger()
        win_sw = WorkingWindow(max_tokens=500, ledger=ledger_sw, default_tail_entries=2)
        win_sw.append("system", "Pinned rules", entry_id="sys", tokens=20, anchors=("system",), is_pinned=True)
        win_sw.append("tool", "Old file dump 1", entry_id="old-1", tokens=80)
        win_sw.append("assistant", "Critical hypothesis H1", entry_id="hyp-1", tokens=30, hypothesis_id="H1")
        win_sw.append("tool", "Old file dump 2", entry_id="old-2", tokens=90)
        win_sw.append("tool", "Recent tail 1", entry_id="tail-1", tokens=40)
        win_sw.append("assistant", "Recent tail 2", entry_id="tail-2", tokens=35)

        out_sw = win_sw.compact(
            reason="Clean subtask completion",
            keep_anchors=["system", AnchorTag.hypothesis_tag("H1")],
            mode=CompactionMode.SLIDING_WINDOW_ANCHORS,
        )
        self.assertEqual(out_sw.evicted_entry_ids, ("old-1", "old-2"))
        self.assertEqual(win_sw.get_entry_ids(), ("sys", "hyp-1", "tail-1", "tail-2"))
        self.assertEqual(out_sw.tokens_reclaimed, 170)
        self.assertIsNone(out_sw.summary_entry_id)
        # Evicted entries remain losslessly retrievable from the immutable ledger.
        self.assertEqual(ledger_sw.get_by_id("old-1").content, "Old file dump 1")
        self.assertEqual(ledger_sw.get_record("old-2").evicted_by_compaction, out_sw.compaction_id)
        self.assertTrue(ledger_sw.verify_integrity())

        # Mode 2: summary_block_replacement
        ledger_sb = ImmutableArchiveLedger()
        win_sb = WorkingWindow(max_tokens=500, ledger=ledger_sb, default_tail_entries=2)
        win_sb.append("system", "Pinned rules", entry_id="sys", tokens=20, anchors=("system",), is_pinned=True)
        win_sb.append("tool", "Old file dump 1", entry_id="old-1", tokens=80, phase="phase_a")
        win_sb.append("assistant", "Critical hypothesis H1", entry_id="hyp-1", tokens=30, phase="phase_a", hypothesis_id="H1")
        win_sb.append("tool", "Old file dump 2", entry_id="old-2", tokens=90, phase="phase_a")
        win_sb.append("tool", "Recent tail 1", entry_id="tail-1", tokens=40, phase="phase_b")
        win_sb.append("assistant", "Recent tail 2", entry_id="tail-2", tokens=35, phase="phase_b")

        summarizer = DeterministicSummarizer()
        out_sb = win_sb.compact(
            reason="Summarize phase_a logs",
            keep_anchors=["system", AnchorTag.hypothesis_tag("H1")],
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            summarizer=summarizer,
        )
        self.assertIsNotNone(out_sb.summary_entry_id)
        self.assertEqual(out_sb.evicted_entry_ids, ("old-1", "old-2"))
        self.assertGreater(out_sb.tokens_reclaimed, 50)
        active_ids = win_sb.get_entry_ids()
        self.assertIn("sys", active_ids)
        self.assertIn("hyp-1", active_ids)
        self.assertIn("tail-1", active_ids)
        self.assertIn("tail-2", active_ids)
        self.assertIn(out_sb.summary_entry_id, active_ids)

        summary_entry = ledger_sb.get_by_id(out_sb.summary_entry_id or "")
        self.assertTrue(summary_entry.is_summary)
        self.assertIn("[COMPACTION SUMMARY]", summary_entry.content)
        self.assertEqual(summary_entry.archived_refs, ("old-1", "old-2"))
        self.assertTrue(ledger_sb.verify_integrity())

    def test_heavy_pinned_anchors_respect_target_budget_without_infinite_loop(self) -> None:
        window = WorkingWindow(max_tokens=200, default_tail_entries=2)
        for idx in range(1, 5):
            window.append(
                "system",
                f"Heavy pinned block {idx} " + ("detail " * 20),
                entry_id=f"pin-{idx}",
                tokens=45,
                anchors=("system", "goal"),
                is_pinned=True,
            )
        self.assertEqual(window.current_tokens, 180)

        outcome = window.compact(
            reason="Emergency target enforcement on heavy anchors",
            keep_anchors=["system", "goal"],
            mode=CompactionMode.SLIDING_WINDOW_ANCHORS,
            target_tokens=100,
        )
        self.assertLessEqual(outcome.tokens_after, 100)
        self.assertLessEqual(window.current_tokens, 100)
        self.assertTrue(window.has_anchor("system"))
        self.assertTrue(window.ledger.verify_integrity())

    def test_tiny_evicted_spans_never_inflate_tokens_or_undercount_summary(self) -> None:
        # 1. Near max_tokens (94/100 with a 2-token evicted entry)
        win_near_max = WorkingWindow(max_tokens=100, default_tail_entries=1)
        win_near_max.append("system", "Pinned", entry_id="sys", tokens=52, anchors=("system",), is_pinned=True)
        win_near_max.append("tool", "ok", entry_id="tiny-evict", tokens=2)
        win_near_max.append("assistant", "Tail", entry_id="tail", tokens=40)
        self.assertEqual(win_near_max.current_tokens, 94)

        out_94 = win_near_max.compact(
            reason="Compact tiny 2-token span near max_tokens",
            keep_anchors=["system"],
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            summarizer=DeterministicSummarizer(),
        )
        self.assertLessEqual(out_94.tokens_after, 94)
        self.assertLessEqual(win_near_max.current_tokens, 100)
        if out_94.summary_entry_id is not None:
            sum_entry = win_near_max.ledger.get_by_id(out_94.summary_entry_id)
            self.assertEqual(sum_entry.tokens, win_near_max.estimate_tokens(sum_entry.content))
            self.assertLessEqual(sum_entry.tokens, 2)

        # 2. 1-token evicted span (93/100) must produce a true 1-token summary without undercounting.
        win_1tok = WorkingWindow(max_tokens=100, default_tail_entries=1)
        win_1tok.append("system", "Pinned", entry_id="sys", tokens=52, anchors=("system",), is_pinned=True)
        win_1tok.append("tool", "x", entry_id="one-tok", tokens=1)
        win_1tok.append("assistant", "Tail", entry_id="tail", tokens=40)
        out_1 = win_1tok.compact(
            reason="Compact 1-token span",
            keep_anchors=["system"],
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            summarizer=DeterministicSummarizer(),
        )
        self.assertLessEqual(out_1.tokens_after, 93)
        self.assertIsNotNone(out_1.summary_entry_id)
        sum_1 = win_1tok.ledger.get_by_id(out_1.summary_entry_id or "")
        self.assertEqual(sum_1.tokens, 1)
        self.assertEqual(win_1tok.estimate_tokens(sum_1.content), 1)

        # 3. Tiny window WorkingWindow(max_tokens=10)
        win_tiny = WorkingWindow(max_tokens=10, default_tail_entries=1)
        win_tiny.append("system", "sys", entry_id="s", tokens=3, anchors=("system",), is_pinned=True)
        win_tiny.append("tool", "old", entry_id="o", tokens=3)
        win_tiny.append("assistant", "tail", entry_id="t", tokens=3)
        out_tiny = win_tiny.compact(
            reason="Tiny window summary compaction",
            keep_anchors=["system"],
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            summarizer=DeterministicSummarizer(),
        )
        self.assertLessEqual(out_tiny.tokens_after, 9)
        self.assertLessEqual(win_tiny.current_tokens, 10)
        if out_tiny.summary_entry_id is not None:
            sum_tiny = win_tiny.ledger.get_by_id(out_tiny.summary_entry_id)
            self.assertEqual(sum_tiny.tokens, win_tiny.estimate_tokens(sum_tiny.content))
            self.assertLessEqual(sum_tiny.tokens, 3)

    def test_single_pass_target_tokens_summary_mode_pass1_and_pass2_invariants(self) -> None:
        # Pass 1 tail trimming under SUMMARY_BLOCK_REPLACEMENT
        win_p1 = WorkingWindow(max_tokens=200, default_tail_entries=2)
        win_p1.append("system", "Sys", entry_id="sys", tokens=20, anchors=("system",), is_pinned=True)
        win_p1.append("tool", "Old dump", entry_id="old-1", tokens=40)
        win_p1.append("tool", "Tail older", entry_id="tail-1", tokens=50)
        win_p1.append("assistant", "Tail newest", entry_id="tail-2", tokens=30)
        pre_ids_p1 = set(win_p1.get_entry_ids())

        out_p1 = win_p1.compact(
            reason="Enforce target_tokens requiring tail-1 eviction",
            keep_anchors=["system"],
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            target_tokens=80,
            summarizer=DeterministicSummarizer(),
        )
        self.assertLessEqual(out_p1.tokens_after, 80)
        self.assertLessEqual(set(out_p1.evicted_entry_ids), pre_ids_p1)
        self.assertEqual(out_p1.evicted_entry_ids, ("old-1", "tail-1"))
        active_summaries_p1 = [e for e in win_p1.get_entries() if e.is_summary]
        self.assertEqual(len(active_summaries_p1), 1)
        self.assertEqual(active_summaries_p1[0].archived_refs, out_p1.evicted_entry_ids)

        # Pass 2 partial and deep pinned folding under SUMMARY_BLOCK_REPLACEMENT
        for target in (70, 20, 0):
            win_p2 = WorkingWindow(max_tokens=200, default_tail_entries=1)
            win_p2.append("system", "Pin 1", entry_id="pin-1", tokens=40, anchors=("system",), is_pinned=True)
            win_p2.append("system", "Pin 2", entry_id="pin-2", tokens=40, anchors=("goal",), is_pinned=True)
            win_p2.append("tool", "Old", entry_id="old-1", tokens=35)
            win_p2.append("assistant", "Tail", entry_id="tail-1", tokens=25)
            pre_ids_p2 = set(win_p2.get_entry_ids())

            out_p2 = win_p2.compact(
                reason=f"Fold test target={target}",
                keep_anchors=["system", "goal"],
                mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
                target_tokens=target,
                summarizer=DeterministicSummarizer(),
            )
            self.assertLessEqual(out_p2.tokens_after, target)
            self.assertEqual(win_p2.current_tokens, out_p2.tokens_after)
            self.assertLessEqual(set(out_p2.evicted_entry_ids), pre_ids_p2)
            active_summaries_p2 = [e for e in win_p2.get_entries() if e.is_summary]
            self.assertLessEqual(len(active_summaries_p2), 1)
            if active_summaries_p2:
                self.assertEqual(active_summaries_p2[0].archived_refs, out_p2.evicted_entry_ids)
                self.assertEqual(
                    active_summaries_p2[0].tokens,
                    win_p2.estimate_tokens(active_summaries_p2[0].content),
                )
            else:
                self.assertEqual(target, 0)

    def test_summary_block_does_not_inherit_unkept_hypotheses_or_active_edit(self) -> None:
        window = WorkingWindow(max_tokens=300, default_tail_entries=1)
        window.append("system", "Sys", entry_id="sys", tokens=20, anchors=("system",), is_pinned=True)
        window.append(
            "assistant",
            "Discarded hypothesis",
            entry_id="stale-hyp",
            tokens=50,
            anchors=("active_edit", "decision:old"),
            hypothesis_id="H_stale",
        )
        window.append("tool", "Recent output", entry_id="tail", tokens=30)

        outcome = window.compact(
            reason="Drop unkept stale hypothesis and transient active_edit",
            keep_anchors=[],
            mode=CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
            summarizer=DeterministicSummarizer(),
        )
        self.assertIsNotNone(outcome.summary_entry_id)
        self.assertFalse(window.has_hypothesis("H_stale"))
        self.assertFalse(window.has_anchor("active_edit"))
        self.assertFalse(window.has_anchor("decision:old"))
        summary_entry = window.ledger.get_by_id(outcome.summary_entry_id or "")
        self.assertEqual(summary_entry.anchors, (AnchorTag.SUMMARY.value,))

    def test_deterministic_token_estimator(self) -> None:
        self.assertEqual(estimate_tokens(""), 1)
        self.assertEqual(estimate_tokens("   "), 1)
        t_short = estimate_tokens("fix bug")
        t_long = estimate_tokens("fix bug in authentication refresh token rotation handler module")
        self.assertGreater(t_long, t_short)
        self.assertEqual(
            t_long,
            estimate_tokens("fix bug in authentication refresh token rotation handler module"),
        )


if __name__ == "__main__":
    unittest.main()
