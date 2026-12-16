"""Autonomous context compaction with phase-boundary guards and safety-net fallback."""

from __future__ import annotations

from autonomous_compactor.cli import run_guard_demo, run_multi_seed_benchmark
from autonomous_compactor.ledger import (
    AnchorTag,
    ArchivedRecord,
    CompactionArchiveEvent,
    CompactionMode,
    ContextEntry,
    ImmutableArchiveLedger,
    WorkingWindow,
    estimate_tokens,
)
from autonomous_compactor.llm_adapter import (
    CompactionDecision,
    DeterministicSummarizer,
    LLMCompactionAdapter,
)
from autonomous_compactor.metrics import (
    CompactionTelemetry,
    SessionComparisonReport,
    compare_policies,
    compute_policy_telemetry,
    run_simulated_session,
)
from autonomous_compactor.policy import (
    COMPACT_CONTEXT_TOOL_SCHEMA,
    CompactionPolicy,
    CompactionResult,
    DeferredCompactionRequest,
    PendingToolPlan,
    PhaseGuard,
    TransactionState,
)

__all__ = [
    "AnchorTag",
    "ArchivedRecord",
    "COMPACT_CONTEXT_TOOL_SCHEMA",
    "CompactionArchiveEvent",
    "CompactionDecision",
    "CompactionMode",
    "CompactionPolicy",
    "CompactionResult",
    "CompactionTelemetry",
    "ContextEntry",
    "DeferredCompactionRequest",
    "DeterministicSummarizer",
    "ImmutableArchiveLedger",
    "LLMCompactionAdapter",
    "PendingToolPlan",
    "PhaseGuard",
    "SessionComparisonReport",
    "TransactionState",
    "WorkingWindow",
    "compare_policies",
    "compute_policy_telemetry",
    "estimate_tokens",
    "run_guard_demo",
    "run_multi_seed_benchmark",
    "run_simulated_session",
]
