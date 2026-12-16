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

```mermaid
flowchart TD
    A["Agent Step / Tool Output"] --> B["CompactionPolicy.append_entry"]
    B --> C["ImmutableArchiveLedger (SHA-256 Hash Chain)"]
    B --> D{"Window Usage >= 85% Hard Cap?"}
    D -- "Yes (Safety Net)" --> E["Auto-Anchor Open Hypotheses & Files"]
    E --> F["Execute Fallback Compaction (< 85% Target)"]
    D -- "No" --> G["Agent Invokes compact_context(reason, keep_anchors)"]
    G --> H{"PhaseGuard Has Unverified Edits or Pending Plans?"}
    H -- "Yes & Usage < 85%" --> I["Defer Compaction (Zero State Loss)"]
    I --> J["Verification Passes & Transaction Commits"]
    J --> K["Flush Queued Compaction at Clean Phase Boundary"]
    H -- "No (Clean Boundary)" --> L["Execute Dual-Mode Compaction"]
    F --> M["Active WorkingWindow Updated"]
    K --> M
    L --> M
```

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

By default—and whenever `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` are unset or empty (`""`)—`LLMCompactionAdapter` runs 100% offline using `DeterministicSummarizer` with zero network requests. To enable live HTTP compaction summary synthesis via stdlib `urllib.request`, set either environment variable:

```bash
# OpenAI (defaults to model slug gpt-4o-mini)
export OPENAI_API_KEY="sk-..."

# Or Anthropic (defaults to model slug claude-3-5-sonnet-20241022)
export ANTHROPIC_API_KEY="sk-ant-..."
```

If a live HTTP request times out or returns an error, `LLMCompactionAdapter` records the error in `last_error`, increments `fallback_count`, and falls back deterministically to `DeterministicSummarizer` without interrupting the session.
