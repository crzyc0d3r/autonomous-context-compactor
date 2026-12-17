# Autonomous Context Compactor

**Opportunistic Model-Triggered Context Compaction with Phase-Boundary Guards and 85% Safety-Net Fallback**

## Overview

Fixed-percentage context compaction (such as a blind 85% token threshold) frequently triggers in the middle of multi-file edits or iterative debugging loops, evicting active root-cause hypotheses right before verification finishes.

`autonomous-context-compactor` implements an agent-callable `compact_context(reason, keep_anchors, mode)` tool paired with a transactional **Phase-Boundary Guard** (`PhaseGuard`), an append-only SHA-256 hash-chained **Immutable Archive Ledger** (`ImmutableArchiveLedger`), dual window compaction strategies, and an automatic **85% Hard-Cap Safety-Net Fallback**:

1. **First-Class `compact_context` Tool**: Exposed directly as a JSON-schema tool definition and callable handler so an agent compacts context opportunistically at verified subtask boundaries rather than waiting for an arbitrary token ceiling.
2. **Transactional Phase-Boundary Guard (`PhaseGuard`)**: Tracks open file-edit transactions (`begin_edit`, `record_verification`, `commit_transaction`, `abort_transaction`), pending multi-step tool plans (`register_pending_tool_plan`, `advance_tool_plan`, `complete_tool_plan`), and active debugging hypotheses. If `compact_context` is called while unverified edits or pending tool plans remain open and utilization is below the `85%` emergency budget, compaction is safely **deferred** (`status="deferred"`) with zero context loss until verification completes.
3. **85% Hard-Cap Safety-Net Fallback**: If the agent never invokes `compact_context` (or encounters an unexpectedly large tool output spike reaching `>= 85%` of `max_tokens`), automatic safety-net compaction fires reliably and auto-anchors active open hypotheses and open edit tags so active work survives emergency recovery.
4. **Dual Compaction Modes & Lossless Ledger**:
   - `sliding_window_anchors`: Retains pinned entries, requested `keep_anchors`, and the recent sliding tail verbatim while archiving evicted entries in the SHA-256 hash-chained `ImmutableArchiveLedger`.
   - `summary_block_replacement`: Replaces older compressible spans with a structured `[COMPACTION SUMMARY]` block containing preserved hypotheses, subtask outcomes, archived entry IDs, SHA-256 digests, and exact token accounting.

### Architectural References

- LangChain Engineering — Autonomous Context Compression: https://www.langchain.com/blog/autonomous-context-compression
- Letta v1 SDK — Message Compaction Architecture: https://docs.letta.com/v1-sdk/messages/compaction

## Architecture Flow

![Agent context is compacted at a clean phase boundary or automatically at 85% usage.](docs/architecture.svg)

## CODE MAP

| File | Responsibility |
| --- | --- |
| `autonomous_compactor/__init__.py` | Public package exports for ledger, window, guard, policy, adapter, telemetry, and simulation helpers. |
| `autonomous_compactor/__main__.py` | Module execution entrypoint enabling `python -m autonomous_compactor`. |
| `autonomous_compactor/ledger.py` | `ContextEntry`, `ImmutableArchiveLedger` with SHA-256 hash-chain verification, `WorkingWindow`, deterministic token estimator, and dual compaction modes. |
| `autonomous_compactor/llm_adapter.py` | `DeterministicSummarizer` offline compaction engine and optional stdlib `urllib.request` `LLMCompactionAdapter` (`gpt-4o-mini` / `claude-3-5-sonnet-20241022`) with zero-network offline fallback. |
| `autonomous_compactor/policy.py` | `COMPACT_CONTEXT_TOOL_SCHEMA`, `PhaseGuard`, `TransactionState`, `PendingToolPlan`, `CompactionPolicy`, mid-edit deferral queue, and 85% hard-cap fallback. |
| `autonomous_compactor/metrics.py` | `CompactionTelemetry`, `SessionComparisonReport`, and deterministic 3-task multi-phase coding workflow simulator (`run_simulated_session`, `compare_policies`). |
| `autonomous_compactor/cli.py` | CLI parser and subcommands (`simulate`, `demo-guard`, `benchmark`) supporting formatted tables and deterministic `--json` output. |
| `tests/__init__.py` | Test package initializer for `unittest` discovery. |
| `tests/test_ledger.py` | Unit tests for SHA-256 ledger integrity, tamper detection, defensive copy isolation, strict budget validation, and dual compaction modes. |
| `tests/test_policy_guard.py` | Unit tests for mid-refactor deferral, verification/commit lifecycle, emergency 85% override, pending tool plans, and automatic 85% hard-cap fallback. |
| `tests/test_metrics_benchmark.py` | Unit tests for the 3-task head-to-head benchmark comparing opportunistic phase-guarded compaction against fixed-threshold compaction across multiple seeds. |
| `tests/test_cli_and_adapter.py` | Unit tests for CLI subcommands, exit codes, cross-process `PYTHONHASHSEED` determinism, offline empty-key fallback, and mocked HTTP error recovery. |
| `tests/test_use_cases.py` | End-to-end unit tests for all three practical use cases, defensive copy isolation, strict input validation, `PYTHONHASHSEED` determinism, and offline benchmark CLI/schema verification. |
| `use_cases/__init__.py` | Public registry (`USE_CASE_SPECS`) and dispatch helpers (`run_use_case`, `run_all_use_cases`) for practical use cases. |
| `use_cases/__main__.py` | Module execution entrypoint enabling `python -m use_cases` and `python -m use_cases --json`. |
| `use_cases/_common.py` | Shared strict input validators (non-bool integers, finite ratios, generator materialization, JSON-serializable metadata) and deep-copy utilities. |
| `use_cases/incident_warroom_triage.py` | Production incident triage scenario exercising competing hypotheses, `PendingToolPlan` + edit deferral, 85% telemetry burst recovery, and SHA-256 forensic archive verification. |
| `use_cases/schema_migration_rollback.py` | Multi-file database migration scenario exercising overlapping transactions, failed dry-run verification, `abort_transaction` rollback, partial-commit deferral, and final `deferred_flush`. |
| `use_cases/compliance_audit_pipeline.py` | Long-horizon multi-module security audit exceeding window capacity via offline `LLMCompactionAdapter` decisions, comparing summary replacement, sliding anchors, and fixed thresholds with SHA-256 ledger replay. |
| `benchmarks/__init__.py` | Package exports for the offline benchmark harness. |
| `benchmarks/bench_use_cases.py` | Wall-clock (`time.perf_counter`) and isolated peak-memory (`tracemalloc`) benchmark harness with symmetric baselines and multi-scale audit profiling (`python -m benchmarks.bench_use_cases --json`). |

## Run & Test Instructions

Requires **Python 3.10+** with zero third-party packages (`requirements.txt` uses standard library modules only).

### 1. Run the 3-Task Head-to-Head Simulation (Default)

```bash
python -m autonomous_compactor
python -m autonomous_compactor simulate --seed 42 --max-tokens 1200 --hard-cap 0.85 --mode summary_block_replacement
python -m autonomous_compactor simulate --seed 42 --mode sliding_window_anchors --json
```

### 2. Run the Mid-Refactor Guard & 85% Fallback Demonstration

```bash
python -m autonomous_compactor demo-guard
python -m autonomous_compactor demo-guard --json
```

### 3. Run the Multi-Seed Benchmark

```bash
python -m autonomous_compactor benchmark --seeds 42,101,202,303,404
python -m autonomous_compactor benchmark --seeds 42,101,202,303,404 --json
```

### 4. Run the Offline Unit Test Suite

```bash
python -B -m unittest discover -s tests -v
```

### 5. Optional Live LLM Summarizer Configuration

The CLI demos and benchmarks always use `DeterministicSummarizer`. In Python, `CompactionPolicy` defaults to `LLMCompactionAdapter`, which uses the offline summarizer when both API keys are unset or empty. To request live HTTP summaries, set one provider key before constructing the policy.

```bash
# OpenAI (defaults to model slug gpt-4o-mini)
export OPENAI_API_KEY="sk-..."

# Or Anthropic (defaults to model slug claude-3-5-sonnet-20241022)
export ANTHROPIC_API_KEY="sk-ant-..."
```

If a live HTTP request times out or returns an error, `LLMCompactionAdapter` records the error in `last_error`, increments `fallback_count`, and falls back deterministically to `DeterministicSummarizer` without interrupting the session.

## Practical Use Cases

Three deterministic, offline operational scenarios live under `use_cases/` and directly exercise `CompactionPolicy`, `PhaseGuard`, `WorkingWindow`, `ImmutableArchiveLedger`, `DeterministicSummarizer`, `LLMCompactionAdapter`, and `compute_policy_telemetry`:

1. **Production Incident War-Room Triage & Forensic Recovery** (`use_cases/incident_warroom_triage.py`):
   - Models a P1 checkout-latency outage with competing hypotheses (`H_dns_ttl` refuted vs. `H_redis_pool` active), an open remediation config transaction (`infra/redis_pool.yaml`), and a 3-step `PendingToolPlan`.
   - Uses `DeterministicSummarizer.decide_compaction()` and `CompactionPolicy.handle_tool_call()` at clean phase transitions, defers mid-remediation compaction while both edit and plan blockers are open, survives an unexpected 85% telemetry burst via emergency auto-anchoring (`100%` active hypothesis and open remediation edit retention vs. `0%` for the symmetric fixed-threshold baseline), and verifies `100%` lossless recovery of evicted telemetry records against pre-ingestion payloads and SHA-256 digests in `ImmutableArchiveLedger`.
2. **Multi-File Schema Migration with Failed-Verification Rollback** (`use_cases/schema_migration_rollback.py`):
   - Models a coordinated 3-file database migration (`db/migrations/0042_invoice_idx.sql`, `models/invoice.py`, `services/billing_sync.py`) where dry-run verification fails on the third file.
   - Proves `PhaseGuard` blocks premature compaction and premature commits across overlapping transactions, preserves `100%` of rollback context and sibling-file anchors through `record_verification(..., passed=False)` and `abort_transaction`, suppresses premature flushes on partial commits, and executes `deferred_flush` only once the final file commits (`0` vs. `2` mid-migration interruptions compared with unguarded eager compaction).
3. **Long-Horizon Code Security Audit with Ledger Replay & Mode Trade-Offs** (`use_cases/compliance_audit_pipeline.py`):
   - Drives an 8-module security audit (`3.09x` window capacity by default, scalable from 2 to 24 modules) using offline `LLMCompactionAdapter(offline_only=True)` decisions (`0` live network calls).
   - Always compares `summary_block_replacement`, `sliding_window_anchors`, and `fixed_threshold` on the identical event stream (`100%` confirmed finding recall for both guarded modes vs. `25%` for the fixed-threshold baseline, eliminating `3` mid-module interruptions; under very tight window budgets such as `200–400` tokens, `sliding_window_anchors` avoids summary-block overhead and maintains `100%` finding recall) and replays the full SHA-256 hash chain via `query_by_range`, `query_by_anchor`, and `get_record`.

```bash
python -B -m use_cases
python -B -m use_cases --json
python -B -m use_cases --use-case schema_migration_rollback --mode sliding_window_anchors --json
```

## Benchmarks

Run the offline benchmark harness (using `time.perf_counter()` wall-clock timing with fixture setup excluded from timed loops and isolated `tracemalloc` peak memory passes):

```bash
python -B -m benchmarks.bench_use_cases
python -B -m benchmarks.bench_use_cases --runs 20 --seed 42 --json
```

Measured locally on Python 3.13.9 (Windows, `--runs 20 --seed 42 --max-tokens 1200 --hard-cap 0.85`; latency varies by hardware while all quality metrics are deterministic):

| Use Case | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak (KB) | Baseline Mean (ms) | Key Quality Delta vs. Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `incident_warroom_triage` | 2.819 | 2.526 | 3.952 | 354.7 | 69.8 | 1.442 (`fixed_threshold`) | `100%` vs. `0%` hypothesis & open-edit retention after 85% burst; `100%` forensic recovery |
| `schema_migration_rollback` | 1.186 | 1.180 | 1.208 | 843.2 | 43.9 | 1.671 (`unguarded_eager`) | `100%` vs. `0%` rollback context retention; `0` vs. `2` mid-migration interruptions |
| `compliance_audit_pipeline` (`summary_block_replacement`) | 7.177 | 6.974 | 8.095 | 139.3 | 122.1 | 4.218 (`fixed_threshold`) | `100%` vs. `25%` finding recall at `3.09x` window capacity; `0` vs. `3` interruptions |
| `compliance_audit_pipeline` (`sliding_window_anchors`) | 5.679 | 4.681 | 7.564 | 176.1 | 99.9 | 4.218 (`fixed_threshold`) | `100%` vs. `25%` finding recall (`3439` tokens reclaimed, faster & leaner than summary mode) |

Multi-scale audit workload scaling (`summary_block_replacement` vs. `fixed_threshold`; 10 timed runs at 4 and 12 modules, 20 runs reused at 8 modules):

| Audit Modules | Context Expansion | Mean (ms) | P95 (ms) | Peak (KB) | Baseline Mean (ms) | Baseline Peak (KB) | Summary Finding Recall | Fixed Finding Recall | Fixed Interruptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1.56x | 3.335 | 3.359 | 72.2 | 1.891 | 58.1 | 100.00% | 50.00% | 1 |
| 8 | 3.09x | 7.177 | 8.095 | 122.1 | 4.218 | 92.7 | 100.00% | 25.00% | 3 |
| 12 | 4.62x | 12.239 | 16.421 | 173.7 | 5.671 | 127.5 | 100.00% | 16.67% | 5 |
