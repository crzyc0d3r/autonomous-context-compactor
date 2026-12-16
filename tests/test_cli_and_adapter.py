"""Tests for CLI commands, PYTHONHASHSEED determinism, and LLMCompactionAdapter offline/mocked modes."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import urllib.error

from autonomous_compactor.cli import main
from autonomous_compactor.ledger import CompactionMode, ContextEntry
from autonomous_compactor.llm_adapter import DeterministicSummarizer, LLMCompactionAdapter


class _FakeHTTPResponse:
    """In-memory context manager mocking urllib.request.urlopen responses."""

    def __init__(self, payload: dict | str) -> None:
        raw = payload if isinstance(payload, str) else json.dumps(payload)
        self._bytes = raw.encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestAdapterAndCLI(unittest.TestCase):
    """Verify zero-network offline fallback, mocked HTTP error handling, and CLI determinism."""

    def _sample_entries(self) -> list[ContextEntry]:
        return [
            ContextEntry(
                entry_id="e1",
                seq=1,
                role="assistant",
                content="HYPOTHESIS H1: Stale cache entry served during concurrent refresh.",
                tokens=25,
                phase="task_1",
                hypothesis_id="H1",
            ),
            ContextEntry(
                entry_id="e2",
                seq=2,
                role="tool",
                content="Executed 42 unit tests in auth suite; verified mutex fix resolves race.",
                tokens=30,
                phase="task_1",
                anchors=("verification",),
            ),
        ]

    def test_empty_api_keys_trigger_offline_fallback_with_zero_network_calls(self) -> None:
        network_calls = 0

        def forbidden_urlopen(*args, **kwargs):
            nonlocal network_calls
            network_calls += 1
            raise AssertionError("urlopen must never be called when API keys are empty")

        adapter = LLMCompactionAdapter(
            env={"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "   "},
            urlopen_fn=forbidden_urlopen,
        )
        self.assertFalse(adapter.is_live_configured)
        self.assertEqual(adapter.active_provider, "offline")

        entries = self._sample_entries()
        summary = adapter.summarize(
            entries,
            reason="Completed task_1",
            keep_anchors=["system", "hypothesis:H1"],
            max_summary_tokens=80,
        )
        self.assertIn("[COMPACTION SUMMARY]", summary)
        self.assertIn("H1", summary)
        self.assertEqual(network_calls, 0)

        decision = adapter.decide_compaction(
            entries * 3,
            phase_transition=True,
            has_open_transactions=False,
            utilization=0.62,
            keep_anchors=["system", "goal"],
        )
        self.assertTrue(decision.should_compact)
        self.assertEqual(decision.source, "deterministic_heuristic")
        tool_call = decision.to_tool_call()
        self.assertIsNotNone(tool_call)
        assert tool_call is not None
        self.assertEqual(tool_call["name"], "compact_context")
        self.assertEqual(network_calls, 0)

    def test_openai_and_anthropic_mocked_live_calls_and_error_recovery(self) -> None:
        entries = self._sample_entries()

        # 1. Mock successful OpenAI summary and decision responses.
        def mock_openai_ok(request, timeout=10.0):
            body = json.loads(request.data.decode("utf-8"))
            self.assertEqual(body["model"], "gpt-4o-mini")
            user_text = body["messages"][-1]["content"]
            if "Respond ONLY with a JSON object" in user_text:
                reply = json.dumps(
                    {
                        "should_compact": True,
                        "reason": "Phase verified cleanly",
                        "keep_anchors": ["system", "decision"],
                        "mode": "summary_block_replacement",
                    }
                )
            else:
                reply = "[COMPACTION SUMMARY] reason=Completed task_1\nPreserved H1 and mutex verification."
            return _FakeHTTPResponse({"choices": [{"message": {"content": reply}}]})

        openai_adapter = LLMCompactionAdapter(
            provider="openai",
            openai_api_key="sk-test-key",
            openai_model="gpt-4o-mini",
            urlopen_fn=mock_openai_ok,
        )
        self.assertTrue(openai_adapter.is_live_configured)
        live_summary = openai_adapter.summarize(entries, reason="Completed task_1", max_summary_tokens=80)
        self.assertIn("Preserved H1", live_summary)
        live_decision = openai_adapter.decide_compaction(
            entries,
            phase_transition=True,
            has_open_transactions=False,
            utilization=0.70,
        )
        self.assertTrue(live_decision.should_compact)
        self.assertEqual(live_decision.source, "live_openai")
        self.assertEqual(openai_adapter.live_calls, 2)
        self.assertEqual(openai_adapter.fallback_count, 0)

        # 2. Mock successful Anthropic response with claude-3-5-sonnet-20241022 slug.
        def mock_anthropic_ok(request, timeout=10.0):
            body = json.loads(request.data.decode("utf-8"))
            self.assertEqual(body["model"], "claude-3-5-sonnet-20241022")
            return _FakeHTTPResponse(
                {"content": [{"text": "Synthesized phase summary preserving H1."}]}
            )

        anthropic_adapter = LLMCompactionAdapter(
            provider="anthropic",
            anthropic_api_key="sk-ant-test",
            anthropic_model="claude-3-5-sonnet-20241022",
            urlopen_fn=mock_anthropic_ok,
        )
        ant_summary = anthropic_adapter.summarize(entries, reason="Task boundary", max_summary_tokens=80)
        self.assertTrue(ant_summary.startswith("[COMPACTION SUMMARY]"))
        self.assertEqual(anthropic_adapter.live_calls, 1)

        # 3. Mock network failure (URLError) and malformed JSON -> graceful deterministic fallback.
        def mock_network_error(request, timeout=10.0):
            raise urllib.error.URLError("simulated offline socket error")

        failing_adapter = LLMCompactionAdapter(
            provider="openai",
            openai_api_key="sk-test-key",
            urlopen_fn=mock_network_error,
        )
        recovered = failing_adapter.summarize(entries, reason="Network outage fallback", max_summary_tokens=80)
        self.assertIn("[COMPACTION SUMMARY]", recovered)
        self.assertEqual(failing_adapter.fallback_count, 1)
        self.assertIsNotNone(failing_adapter.last_error)
        assert failing_adapter.last_error is not None
        self.assertIn("URLError", failing_adapter.last_error)

        def mock_bad_json(request, timeout=10.0):
            return _FakeHTTPResponse("{not-valid-json")

        bad_json_adapter = LLMCompactionAdapter(
            provider="anthropic",
            anthropic_api_key="sk-ant-test",
            urlopen_fn=mock_bad_json,
        )
        dec_fallback = bad_json_adapter.decide_compaction(
            entries * 3,
            phase_transition=True,
            has_open_transactions=False,
            utilization=0.50,
        )
        self.assertTrue(dec_fallback.should_compact)
        self.assertEqual(dec_fallback.source, "deterministic_heuristic")
        self.assertEqual(bad_json_adapter.fallback_count, 1)

    def test_cli_commands_json_and_error_exit_codes(self) -> None:
        # 1. Default simulate command (--json)
        out_sim = io.StringIO()
        err_sim = io.StringIO()
        code_sim = main(["--seed", "42", "--json"], stdout=out_sim, stderr=err_sim)
        self.assertEqual(code_sim, 0)
        parsed_sim = json.loads(out_sim.getvalue())
        self.assertEqual(parsed_sim["seed"], 42)
        self.assertEqual(parsed_sim["opportunistic"]["active_hypothesis_retention"], 1.0)
        self.assertLess(parsed_sim["fixed_threshold"]["active_hypothesis_retention"], 1.0)

        # 2. demo-guard command (--json)
        out_demo = io.StringIO()
        code_demo = main(["demo-guard", "--json"], stdout=out_demo, stderr=io.StringIO())
        self.assertEqual(code_demo, 0)
        parsed_demo = json.loads(out_demo.getvalue())
        self.assertEqual(parsed_demo["stage_1_mid_refactor_deferral"]["status"], "deferred")
        self.assertEqual(parsed_demo["stage_2_post_verification_flush"]["status"], "compacted")
        self.assertEqual(
            parsed_demo["stage_3_hard_cap_fallback"]["triggered_by"], "hard_cap_fallback"
        )
        self.assertTrue(parsed_demo["stage_3_hard_cap_fallback"]["active_hypothesis_retained"])
        self.assertTrue(parsed_demo["ledger_integrity_verified"])

        # 3. benchmark command (text & --json)
        out_bench = io.StringIO()
        code_bench = main(
            ["benchmark", "--seeds", "10,20", "--mode", CompactionMode.SLIDING_WINDOW_ANCHORS.value, "--json"],
            stdout=out_bench,
            stderr=io.StringIO(),
        )
        self.assertEqual(code_bench, 0)
        parsed_bench = json.loads(out_bench.getvalue())
        self.assertEqual(parsed_bench["seeds"], [10, 20])
        self.assertEqual(parsed_bench["aggregate"]["runs"], 2)
        self.assertTrue(parsed_bench["aggregate"]["all_ledgers_verified"])

        # 4. Help returns 0 across top-level and subcommands; invalid args return non-zero with stderr.
        for help_argv in (["--help"], ["simulate", "--help"], ["demo-guard", "--help"], ["benchmark", "--help"]):
            help_out = io.StringIO()
            self.assertEqual(main(help_argv, stdout=help_out, stderr=io.StringIO()), 0)
            self.assertIn("usage:", help_out.getvalue())

        for bad_argv in (
            ["simulate", "--max-tokens", "0"],
            ["simulate", "--max-tokens", "-100"],
            ["simulate", "--hard-cap", "1.5"],
            ["simulate", "--hard-cap", "0.0"],
            ["demo-guard", "--max-tokens", "100", "--hard-cap", "0.005"],
            ["demo-guard", "--max-tokens", "50"],
            ["benchmark", "--seeds", "not_an_int"],
            ["unknown-subcommand"],
        ):
            err_buf = io.StringIO()
            exit_code = main(bad_argv, stdout=io.StringIO(), stderr=err_buf)
            self.assertNotEqual(exit_code, 0, f"Expected non-zero exit code for {bad_argv}")
            self.assertNotEqual(err_buf.getvalue().strip(), "")

    def test_cross_process_determinism_across_pythonhashseed(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        outputs: list[str] = []
        for hash_seed in ("11", "9876"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = hash_seed
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUTF8"] = "1"
            env["OPENAI_API_KEY"] = ""
            env["ANTHROPIC_API_KEY"] = ""
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "autonomous_compactor",
                    "simulate",
                    "--seed",
                    "77",
                    "--json",
                ],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout)

        self.assertEqual(outputs[0], outputs[1])
        decoded = json.loads(outputs[0])
        self.assertEqual(decoded["opportunistic"]["active_hypothesis_retention"], 1.0)


if __name__ == "__main__":
    unittest.main()
