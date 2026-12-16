"""Compaction telemetry accounting and deterministic multi-task coding benchmark simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Sequence

from autonomous_compactor.ledger import (
    AnchorTag,
    CompactionMode,
    ImmutableArchiveLedger,
    SummarizerProtocol,
    WorkingWindow,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_positive_int,
    validate_ratio,
)
from autonomous_compactor.llm_adapter import DeterministicSummarizer
from autonomous_compactor.policy import CompactionPolicy, CompactionResult, PhaseGuard


def _validate_unit_interval(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a float in [0.0, 1.0]")
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{name} must be within [0.0, 1.0], got {value}")
    return round(numeric, 6)


@dataclass(frozen=True)
class CompactionTelemetry:
    """Quantitative compaction efficiency and state-preservation telemetry for a session."""

    policy_name: str
    max_tokens: int
    hard_cap_ratio: float
    mode: str
    total_entries_ingested: int
    total_tokens_ingested: int
    final_window_tokens: int
    tokens_reclaimed: int
    compression_ratio: float
    peak_window_utilization: float
    compaction_count: int
    opportunistic_compactions: int
    hard_cap_fallbacks: int
    deferred_compactions: int
    mid_task_interruptions: int
    mid_task_interruptions_avoided: int
    preserved_anchor_fidelity: float
    active_hypothesis_retention: float
    hypothesis_checks_passed: int
    hypothesis_checks_total: int
    anchor_checks_passed: int
    anchor_checks_total: int
    ledger_integrity_verified: bool

    def __post_init__(self) -> None:
        validate_non_empty_str(self.policy_name, "policy_name")
        validate_positive_int(self.max_tokens, "max_tokens")
        validate_ratio(self.hard_cap_ratio, "hard_cap_ratio")
        validate_non_empty_str(self.mode, "mode")
        validate_non_negative_int(self.total_entries_ingested, "total_entries_ingested")
        validate_non_negative_int(self.total_tokens_ingested, "total_tokens_ingested")
        validate_non_negative_int(self.final_window_tokens, "final_window_tokens")
        validate_non_negative_int(self.tokens_reclaimed, "tokens_reclaimed")
        object.__setattr__(
            self,
            "compression_ratio",
            _validate_unit_interval(self.compression_ratio, "compression_ratio"),
        )
        object.__setattr__(
            self,
            "peak_window_utilization",
            _validate_unit_interval(self.peak_window_utilization, "peak_window_utilization"),
        )
        validate_non_negative_int(self.compaction_count, "compaction_count")
        validate_non_negative_int(self.opportunistic_compactions, "opportunistic_compactions")
        validate_non_negative_int(self.hard_cap_fallbacks, "hard_cap_fallbacks")
        validate_non_negative_int(self.deferred_compactions, "deferred_compactions")
        validate_non_negative_int(self.mid_task_interruptions, "mid_task_interruptions")
        validate_non_negative_int(
            self.mid_task_interruptions_avoided, "mid_task_interruptions_avoided"
        )
        object.__setattr__(
            self,
            "preserved_anchor_fidelity",
            _validate_unit_interval(self.preserved_anchor_fidelity, "preserved_anchor_fidelity"),
        )
        object.__setattr__(
            self,
            "active_hypothesis_retention",
            _validate_unit_interval(
                self.active_hypothesis_retention, "active_hypothesis_retention"
            ),
        )
        validate_non_negative_int(self.hypothesis_checks_passed, "hypothesis_checks_passed")
        validate_non_negative_int(self.hypothesis_checks_total, "hypothesis_checks_total")
        validate_non_negative_int(self.anchor_checks_passed, "anchor_checks_passed")
        validate_non_negative_int(self.anchor_checks_total, "anchor_checks_total")
        if not isinstance(self.ledger_integrity_verified, bool):
            raise ValueError("ledger_integrity_verified must be a bool")

    def to_dict(self) -> dict[str, Any]:
        """Return a detached serializable dictionary of all telemetry fields."""
        return {
            "policy_name": self.policy_name,
            "max_tokens": self.max_tokens,
            "hard_cap_ratio": self.hard_cap_ratio,
            "mode": self.mode,
            "total_entries_ingested": self.total_entries_ingested,
            "total_tokens_ingested": self.total_tokens_ingested,
            "final_window_tokens": self.final_window_tokens,
            "tokens_reclaimed": self.tokens_reclaimed,
            "compression_ratio": self.compression_ratio,
            "peak_window_utilization": self.peak_window_utilization,
            "compaction_count": self.compaction_count,
            "opportunistic_compactions": self.opportunistic_compactions,
            "hard_cap_fallbacks": self.hard_cap_fallbacks,
            "deferred_compactions": self.deferred_compactions,
            "mid_task_interruptions": self.mid_task_interruptions,
            "mid_task_interruptions_avoided": self.mid_task_interruptions_avoided,
            "preserved_anchor_fidelity": self.preserved_anchor_fidelity,
            "active_hypothesis_retention": self.active_hypothesis_retention,
            "hypothesis_checks_passed": self.hypothesis_checks_passed,
            "hypothesis_checks_total": self.hypothesis_checks_total,
            "anchor_checks_passed": self.anchor_checks_passed,
            "anchor_checks_total": self.anchor_checks_total,
            "ledger_integrity_verified": self.ledger_integrity_verified,
        }


@dataclass(frozen=True)
class SessionComparisonReport:
    """Head-to-head benchmark comparison between opportunistic guarded and fixed-threshold policies."""

    seed: int
    max_tokens: int
    hard_cap_ratio: float
    mode: str
    opportunistic: CompactionTelemetry
    fixed_threshold: CompactionTelemetry
    hypothesis_retention_gain: float
    anchor_fidelity_gain: float
    interruptions_eliminated: int

    def to_dict(self) -> dict[str, Any]:
        """Return a detached serializable dictionary of the benchmark comparison."""
        return {
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "hard_cap_ratio": self.hard_cap_ratio,
            "mode": self.mode,
            "opportunistic": self.opportunistic.to_dict(),
            "fixed_threshold": self.fixed_threshold.to_dict(),
            "hypothesis_retention_gain": round(self.hypothesis_retention_gain, 6),
            "anchor_fidelity_gain": round(self.anchor_fidelity_gain, 6),
            "interruptions_eliminated": self.interruptions_eliminated,
        }


def compute_policy_telemetry(
    policy: CompactionPolicy,
    *,
    policy_name: str,
    mode: CompactionMode | str,
    hypothesis_checks: Sequence[bool] = (),
    anchor_checks: Sequence[bool] = (),
    baseline_interruptions: int | None = None,
) -> CompactionTelemetry:
    """Aggregate CompactionTelemetry from a completed CompactionPolicy session."""
    resolved_mode = CompactionMode.from_value(mode)
    events: list[CompactionResult] = policy.history()

    executed = [ev for ev in events if ev.status == "compacted"]
    executed_modes = {ev.mode for ev in executed}
    effective_mode_value = (
        next(iter(executed_modes)).value if len(executed_modes) == 1 else resolved_mode.value
    )
    deferred = [ev for ev in events if ev.status == "deferred"]
    opportunistic = [
        ev for ev in executed if ev.triggered_by in ("agent_tool", "deferred_flush")
    ]
    fallbacks = [
        ev for ev in executed if ev.triggered_by in ("hard_cap_fallback", "emergency_override")
    ]
    interruptions = sum(1 for ev in executed if ev.mid_task_interruption)

    tokens_reclaimed = sum(ev.tokens_reclaimed for ev in executed)
    tokens_before_sum = sum(ev.tokens_before for ev in executed)
    if tokens_before_sum > 0:
        compression_ratio = min(1.0, max(0.0, tokens_reclaimed / tokens_before_sum))
    else:
        compression_ratio = 0.0

    hyp_total = len(hypothesis_checks)
    hyp_passed = sum(1 for passed in hypothesis_checks if passed)
    hyp_retention = (hyp_passed / hyp_total) if hyp_total > 0 else 1.0

    anc_total = len(anchor_checks)
    anc_passed = sum(1 for passed in anchor_checks if passed)
    anc_fidelity = (anc_passed / anc_total) if anc_total > 0 else 1.0

    if baseline_interruptions is not None:
        avoided = max(len(deferred), max(0, baseline_interruptions - interruptions))
    else:
        avoided = len(deferred)

    return CompactionTelemetry(
        policy_name=policy_name,
        max_tokens=policy.window.max_tokens,
        hard_cap_ratio=policy.hard_cap_ratio,
        mode=effective_mode_value,
        total_entries_ingested=policy.total_entries_ingested,
        total_tokens_ingested=policy.total_tokens_ingested,
        final_window_tokens=policy.window.current_tokens,
        tokens_reclaimed=tokens_reclaimed,
        compression_ratio=compression_ratio,
        peak_window_utilization=policy.peak_window_utilization,
        compaction_count=len(executed),
        opportunistic_compactions=len(opportunistic),
        hard_cap_fallbacks=len(fallbacks),
        deferred_compactions=len(deferred),
        mid_task_interruptions=interruptions,
        mid_task_interruptions_avoided=avoided,
        preserved_anchor_fidelity=anc_fidelity,
        active_hypothesis_retention=hyp_retention,
        hypothesis_checks_passed=hyp_passed,
        hypothesis_checks_total=hyp_total,
        anchor_checks_passed=anc_passed,
        anchor_checks_total=anc_total,
        ledger_integrity_verified=policy.window.ledger.verify_integrity(),
    )


@dataclass(frozen=True)
class _TaskSpec:
    phase_name: str
    hypothesis_id: str
    hypothesis_statement: str
    files: tuple[str, ...]
    decision_anchor: str
    decision_summary: str


_THREE_TASK_SPECS: tuple[_TaskSpec, ...] = (
    _TaskSpec(
        phase_name="task_1_auth_race",
        hypothesis_id="H1",
        hypothesis_statement=(
            "HYPOTHESIS H1: Concurrent 401 refresh callers bypass mutex re-check in "
            "auth/session.py and overwrite fresh bearer tokens in auth/cache.py."
        ),
        files=("auth/session.py", "auth/cache.py"),
        decision_anchor="decision:task_1",
        decision_summary=(
            "DECISION task_1: Added double-checked generation counter across auth/session.py "
            "and auth/cache.py; verified concurrent refresh test suite passes."
        ),
    ),
    _TaskSpec(
        phase_name="task_2_pool_leak",
        hypothesis_id="H2",
        hypothesis_statement=(
            "HYPOTHESIS H2: Early generator break in db/cursor.py skips pool release hook "
            "when streaming query raises mid-iteration, starving db/pool.py semaphore."
        ),
        files=("db/pool.py", "db/cursor.py"),
        decision_anchor="decision:task_2",
        decision_summary=(
            "DECISION task_2: Wrapped streaming cursor lifecycle in contextlib.closing and "
            "added idempotent connection return guard in db/pool.py."
        ),
    ),
    _TaskSpec(
        phase_name="task_3_retry_backoff",
        hypothesis_id="H3",
        hypothesis_statement=(
            "HYPOTHESIS H3: Unclamped exponent in net/retry.py computes float delay before "
            "deadline cap check, exhausting total request budget on transient 503 bursts."
        ),
        files=("net/retry.py", "net/client.py"),
        decision_anchor="decision:task_3",
        decision_summary=(
            "DECISION task_3: Clamped exponent bit-shift prior to jitter scaling in net/retry.py "
            "and enforced monotonic deadline budget in net/client.py."
        ),
    ),
)


def run_simulated_session(
    *,
    policy_kind: str = "opportunistic_guarded",
    seed: int = 42,
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
    summarizer: SummarizerProtocol | None = None,
    baseline_interruptions: int | None = None,
) -> tuple[CompactionTelemetry, CompactionPolicy]:
    """Run a deterministic 3-task multi-phase coding workflow under the specified policy_kind."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    validate_positive_int(max_tokens, "max_tokens")
    if max_tokens < 100:
        raise ValueError("max_tokens for simulated 3-task session must be >= 100")
    validate_ratio(hard_cap_ratio, "hard_cap_ratio")
    resolved_mode = CompactionMode.from_value(mode)

    cleaned_kind = validate_non_empty_str(policy_kind, "policy_kind").lower()
    if cleaned_kind not in ("opportunistic_guarded", "fixed_threshold"):
        raise ValueError(
            "policy_kind must be 'opportunistic_guarded' or 'fixed_threshold'"
        )

    is_opportunistic = cleaned_kind == "opportunistic_guarded"
    rng = random.Random(seed)
    active_summarizer = summarizer if summarizer is not None else DeterministicSummarizer()

    ledger = ImmutableArchiveLedger()
    window = WorkingWindow(
        max_tokens=max_tokens,
        ledger=ledger,
        default_tail_entries=2,
    )
    guard = PhaseGuard(initial_phase="bootstrap")
    policy = CompactionPolicy(
        window=window,
        guard=guard,
        summarizer=active_summarizer,
        hard_cap_ratio=hard_cap_ratio,
        target_utilization_ratio=min(0.48, hard_cap_ratio * 0.65),
        default_mode=resolved_mode,
        enable_phase_guard=is_opportunistic,
        enable_auto_hard_cap=True,
        preserve_active_anchors_on_fallback=is_opportunistic,
    )

    # Scale step token budgets proportionally to max_tokens with deterministic seeded variance.
    unit = max(3.0, max_tokens / 28.0)

    def scaled_tokens(multiplier: float) -> int:
        jitter_span = max(1, int(round(unit * 0.04)))
        jitter = rng.randint(-jitter_span, jitter_span)
        raw = int(round(unit * multiplier)) + jitter
        return max(2, min(max_tokens // 3, raw))

    policy.append_entry(
        role="system",
        content="Repository engineering protocol: verify every file edit before committing phase.",
        entry_id="sys-001",
        tokens=scaled_tokens(0.5),
        phase="bootstrap",
        anchors=(AnchorTag.SYSTEM.value,),
        is_pinned=True,
    )
    policy.append_entry(
        role="user",
        content="Complete 3 sequential bugfix tasks: auth token race, DB pool leak, retry backoff.",
        entry_id="goal-001",
        tokens=scaled_tokens(0.5),
        phase="bootstrap",
        anchors=(AnchorTag.GOAL.value,),
        is_pinned=True,
    )

    hypothesis_checks: list[bool] = []
    anchor_checks: list[bool] = []
    completed_decision_anchors: list[str] = []

    for task_idx, spec in enumerate(_THREE_TASK_SPECS, start=1):
        guard.set_phase(spec.phase_name)

        # 1. Task problem report & root-cause hypothesis formulation.
        policy.append_entry(
            role="user",
            content=f"Start {spec.phase_name}: diagnose failing production symptom across {', '.join(spec.files)}.",
            entry_id=f"t{task_idx}-prompt",
            tokens=scaled_tokens(0.9),
            phase=spec.phase_name,
        )
        guard.register_hypothesis(spec.hypothesis_id, spec.hypothesis_statement)
        policy.append_entry(
            role="assistant",
            content=spec.hypothesis_statement,
            entry_id=f"t{task_idx}-hyp",
            tokens=scaled_tokens(0.9),
            phase=spec.phase_name,
            hypothesis_id=spec.hypothesis_id,
        )

        # 2. Open multi-file edit transactions and read primary source modules.
        for file_idx, fpath in enumerate(spec.files, start=1):
            guard.begin_edit(fpath, hypothesis_id=spec.hypothesis_id, current_seq=ledger.next_seq)
            policy.append_entry(
                role="tool",
                content=f"Read {fpath}: module AST, lock acquisition paths, and state transitions.",
                entry_id=f"t{task_idx}-read-{file_idx}",
                tokens=scaled_tokens(2.6),
                phase=spec.phase_name,
                file_path=fpath,
            )

        # 3. Mid-refactor diagnostic test execution and intermediate edit traces.
        policy.append_entry(
            role="tool",
            content=f"Executed reproduction harness for {spec.phase_name}: captured stack trace and timings.",
            entry_id=f"t{task_idx}-repro-log",
            tokens=scaled_tokens(2.4),
            phase=spec.phase_name,
            file_path=spec.files[0],
        )

        # Mid-refactor compaction attempt: guarded policy defers safely below 85% cap.
        if is_opportunistic:
            policy.compact_context(
                reason=f"Mid-refactor probe during {spec.phase_name}",
                keep_anchors=[
                    AnchorTag.SYSTEM.value,
                    AnchorTag.GOAL.value,
                    AnchorTag.DECISION.value,
                    AnchorTag.hypothesis_tag(spec.hypothesis_id),
                ],
                mode=resolved_mode,
            )

        policy.append_entry(
            role="assistant",
            content=f"Drafting coordinated patch across {', '.join(spec.files)} guided by {spec.hypothesis_id}.",
            entry_id=f"t{task_idx}-draft-patch",
            tokens=scaled_tokens(1.9),
            phase=spec.phase_name,
            file_path=spec.files[0],
        )
        policy.append_entry(
            role="tool",
            content=f"Intermediate lint and typecheck output for {', '.join(spec.files)}.",
            entry_id=f"t{task_idx}-lint-log",
            tokens=scaled_tokens(1.9),
            phase=spec.phase_name,
            file_path=spec.files[-1],
        )

        # Checkpoint A: Is active debugging hypothesis still present during final patch synthesis?
        hypothesis_checks.append(window.has_hypothesis(spec.hypothesis_id))

        policy.append_entry(
            role="tool",
            content=f"Integration verification suite for {spec.phase_name}: all assertions passed.",
            entry_id=f"t{task_idx}-verify-log",
            tokens=scaled_tokens(1.6),
            phase=spec.phase_name,
            anchors=(AnchorTag.VERIFICATION.value,),
        )

        # Checkpoint B: Is active debugging hypothesis still present right at verification sign-off?
        hypothesis_checks.append(window.has_hypothesis(spec.hypothesis_id))

        # Verify and commit all open file transactions for this task.
        for fpath in spec.files:
            guard.record_verification(fpath, passed=True)
            guard.commit_transaction(fpath)
        guard.resolve_hypothesis(spec.hypothesis_id)

        # Record durable task decision anchor.
        policy.append_entry(
            role="assistant",
            content=spec.decision_summary,
            entry_id=f"t{task_idx}-decision",
            tokens=scaled_tokens(0.8),
            phase=spec.phase_name,
            anchors=(AnchorTag.DECISION.value, spec.decision_anchor),
        )
        completed_decision_anchors.append(spec.decision_anchor)

        # Phase transition boundary: opportunistic agent calls compact_context cleanly!
        if is_opportunistic:
            keep_list = [
                AnchorTag.SYSTEM.value,
                AnchorTag.GOAL.value,
                AnchorTag.DECISION.value,
            ] + list(completed_decision_anchors)
            policy.handle_tool_call(
                "compact_context",
                {
                    "reason": f"Completed and verified {spec.phase_name}; compacting before next phase.",
                    "keep_anchors": keep_list,
                    "mode": resolved_mode.value,
                },
            )

        # Verify required anchors remain accessible after phase completion.
        anchor_checks.append(window.has_anchor(AnchorTag.SYSTEM.value))
        anchor_checks.append(window.has_anchor(AnchorTag.GOAL.value))
        for dec_anchor in completed_decision_anchors:
            anchor_checks.append(window.has_anchor(dec_anchor))

    telemetry_mode = (
        resolved_mode if is_opportunistic else CompactionMode.SLIDING_WINDOW_ANCHORS
    )
    telemetry = compute_policy_telemetry(
        policy,
        policy_name=cleaned_kind,
        mode=telemetry_mode,
        hypothesis_checks=hypothesis_checks,
        anchor_checks=anchor_checks,
        baseline_interruptions=baseline_interruptions,
    )
    return telemetry, policy


def compare_policies(
    *,
    seed: int = 42,
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
    summarizer: SummarizerProtocol | None = None,
) -> SessionComparisonReport:
    """Run identical seeded 3-task coding sessions comparing fixed-threshold vs opportunistic guarded policy."""
    resolved_mode = CompactionMode.from_value(mode)
    fixed_telemetry, _ = run_simulated_session(
        policy_kind="fixed_threshold",
        seed=seed,
        max_tokens=max_tokens,
        hard_cap_ratio=hard_cap_ratio,
        mode=resolved_mode,
        summarizer=summarizer,
    )
    opportunistic_telemetry, _ = run_simulated_session(
        policy_kind="opportunistic_guarded",
        seed=seed,
        max_tokens=max_tokens,
        hard_cap_ratio=hard_cap_ratio,
        mode=resolved_mode,
        summarizer=summarizer,
        baseline_interruptions=fixed_telemetry.mid_task_interruptions,
    )
    return SessionComparisonReport(
        seed=seed,
        max_tokens=max_tokens,
        hard_cap_ratio=hard_cap_ratio,
        mode=resolved_mode.value,
        opportunistic=opportunistic_telemetry,
        fixed_threshold=fixed_telemetry,
        hypothesis_retention_gain=(
            opportunistic_telemetry.active_hypothesis_retention
            - fixed_telemetry.active_hypothesis_retention
        ),
        anchor_fidelity_gain=(
            opportunistic_telemetry.preserved_anchor_fidelity
            - fixed_telemetry.preserved_anchor_fidelity
        ),
        interruptions_eliminated=(
            fixed_telemetry.mid_task_interruptions
            - opportunistic_telemetry.mid_task_interruptions
        ),
    )
