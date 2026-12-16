"""Opportunistic compact_context tool handler, phase-boundary guard, and 85% safety-net fallback."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from typing import Any, Mapping, Sequence

from autonomous_compactor.ledger import (
    AnchorTag,
    CompactionMode,
    ContextEntry,
    SummarizerProtocol,
    WorkingWindow,
    normalize_anchor_sequence,
    validate_anchor_tag,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_ratio,
)
from autonomous_compactor.llm_adapter import LLMCompactionAdapter


COMPACT_CONTEXT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "compact_context",
        "description": (
            "Opportunistically compact older conversation and tool history at completed "
            "subtasks or verified phase transitions while retaining specified semantic anchors."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Non-empty explanation of why compaction is safe at this boundary.",
                },
                "keep_anchors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Anchor tags (e.g. 'system', 'goal', 'decision', 'hypothesis:H1') to preserve.",
                },
                "mode": {
                    "type": "string",
                    "enum": [
                        CompactionMode.SLIDING_WINDOW_ANCHORS.value,
                        CompactionMode.SUMMARY_BLOCK_REPLACEMENT.value,
                    ],
                    "description": "Compaction strategy to apply.",
                },
            },
            "required": ["reason", "keep_anchors"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class TransactionState:
    """State of a tracked file-edit transaction inside PhaseGuard."""

    transaction_id: str
    file_path: str
    hypothesis_id: str | None
    opened_at_seq: int
    verified: bool = False
    verification_passed: bool | None = None
    status: str = "open"

    def clone(self) -> "TransactionState":
        """Return a detached copy of this TransactionState."""
        return TransactionState(
            transaction_id=self.transaction_id,
            file_path=self.file_path,
            hypothesis_id=self.hypothesis_id,
            opened_at_seq=self.opened_at_seq,
            verified=self.verified,
            verification_passed=self.verification_passed,
            status=self.status,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize transaction state to a detached dictionary."""
        return {
            "transaction_id": self.transaction_id,
            "file_path": self.file_path,
            "hypothesis_id": self.hypothesis_id,
            "opened_at_seq": self.opened_at_seq,
            "verified": self.verified,
            "verification_passed": self.verification_passed,
            "status": self.status,
        }


@dataclass(frozen=True)
class PendingToolPlan:
    """Tracks an in-flight multi-step tool execution plan that must not be interrupted mid-plan."""

    plan_id: str
    steps: tuple[str, ...]
    completed_steps: tuple[str, ...] = ()
    description: str = ""
    hypothesis_id: str | None = None

    @property
    def remaining_steps(self) -> tuple[str, ...]:
        """Steps still waiting to execute."""
        done_count = len(self.completed_steps)
        return self.steps[done_count:]

    def clone(self) -> "PendingToolPlan":
        """Return a detached copy of this PendingToolPlan."""
        return PendingToolPlan(
            plan_id=self.plan_id,
            steps=tuple(self.steps),
            completed_steps=tuple(self.completed_steps),
            description=self.description,
            hypothesis_id=self.hypothesis_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool plan state to a detached dictionary."""
        return {
            "plan_id": self.plan_id,
            "steps": list(self.steps),
            "completed_steps": list(self.completed_steps),
            "remaining_steps": list(self.remaining_steps),
            "description": self.description,
            "hypothesis_id": self.hypothesis_id,
        }


@dataclass(frozen=True)
class DeferredCompactionRequest:
    """Queued compaction request deferred by PhaseGuard while edits or plans were open."""

    reason: str
    keep_anchors: tuple[str, ...]
    mode: CompactionMode
    deferred_at_tokens: int
    deferred_at_utilization: float
    blocking_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize deferred request to a detached dictionary."""
        return {
            "reason": self.reason,
            "keep_anchors": list(self.keep_anchors),
            "mode": self.mode.value,
            "deferred_at_tokens": self.deferred_at_tokens,
            "deferred_at_utilization": round(self.deferred_at_utilization, 6),
            "blocking_reasons": list(self.blocking_reasons),
        }


@dataclass(frozen=True)
class CompactionResult:
    """Structured result returned by compact_context, deferred flush, or 85% fallback."""

    status: str
    triggered_by: str
    mode: CompactionMode
    reason: str
    compaction_id: str | None
    tokens_before: int
    tokens_after: int
    tokens_reclaimed: int
    keep_anchors: tuple[str, ...]
    archived_entry_ids: tuple[str, ...]
    retained_entry_ids: tuple[str, ...]
    summary_entry_id: str | None
    unmatched_anchors: tuple[str, ...]
    blocking_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    mid_task_interruption: bool
    ledger_tip_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize compaction result to a detached dictionary."""
        return {
            "status": self.status,
            "triggered_by": self.triggered_by,
            "mode": self.mode.value,
            "reason": self.reason,
            "compaction_id": self.compaction_id,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_reclaimed": self.tokens_reclaimed,
            "keep_anchors": list(self.keep_anchors),
            "archived_entry_ids": list(self.archived_entry_ids),
            "retained_entry_ids": list(self.retained_entry_ids),
            "summary_entry_id": self.summary_entry_id,
            "unmatched_anchors": list(self.unmatched_anchors),
            "blocking_reasons": list(self.blocking_reasons),
            "warnings": list(self.warnings),
            "mid_task_interruption": self.mid_task_interruption,
            "ledger_tip_digest": self.ledger_tip_digest,
        }


class PhaseGuard:
    """Tracks open file-edit transactions, pending tool plans, and active debugging hypotheses."""

    def __init__(self, initial_phase: str = "init") -> None:
        self._current_phase = validate_non_empty_str(initial_phase, "initial_phase")
        self._open_transactions: dict[str, TransactionState] = {}
        self._completed_transactions: list[TransactionState] = []
        self._pending_plans: dict[str, PendingToolPlan] = {}
        self._active_hypotheses: dict[str, str] = {}
        self._tx_counter: int = 0

    @property
    def current_phase(self) -> str:
        """Name of the currently active workflow phase."""
        return self._current_phase

    def set_phase(self, phase_name: str) -> str:
        """Transition guard to a named workflow phase."""
        cleaned = validate_non_empty_str(phase_name, "phase_name")
        self._current_phase = cleaned
        return self._current_phase

    def register_hypothesis(self, hypothesis_id: str, description: str) -> None:
        """Register or update an active debugging or refactoring hypothesis."""
        cleaned_id = validate_anchor_tag(hypothesis_id)
        cleaned_desc = validate_non_empty_str(description, "description")
        self._active_hypotheses[cleaned_id] = cleaned_desc

    def resolve_hypothesis(self, hypothesis_id: str) -> None:
        """Mark an active hypothesis as resolved once its task completes."""
        cleaned_id = validate_anchor_tag(hypothesis_id)
        self._active_hypotheses.pop(cleaned_id, None)

    def active_hypotheses(self) -> dict[str, str]:
        """Return a detached dictionary of currently active hypotheses."""
        return dict(self._active_hypotheses)

    def begin_edit(
        self,
        file_path: str,
        hypothesis_id: str | None = None,
        *,
        current_seq: int = 0,
    ) -> TransactionState:
        """Open or reset an unverified file-edit transaction."""
        cleaned_path = validate_non_empty_str(file_path, "file_path").replace("\\", "/")
        validate_non_negative_int(current_seq, "current_seq")
        cleaned_hyp: str | None = None
        if hypothesis_id is not None:
            cleaned_hyp = validate_anchor_tag(hypothesis_id)
            if cleaned_hyp not in self._active_hypotheses:
                self._active_hypotheses[cleaned_hyp] = f"Active edit hypothesis for {cleaned_path}"

        self._tx_counter += 1
        tx = TransactionState(
            transaction_id=f"tx-{self._tx_counter:04d}",
            file_path=cleaned_path,
            hypothesis_id=cleaned_hyp,
            opened_at_seq=current_seq,
            verified=False,
            verification_passed=None,
            status="open",
        )
        self._open_transactions[cleaned_path] = tx
        return tx.clone()

    def record_verification(self, file_path: str, passed: bool) -> TransactionState:
        """Record verification test outcome for an open file-edit transaction."""
        if not isinstance(passed, bool):
            raise ValueError("passed must be a boolean")
        cleaned_path = validate_non_empty_str(file_path, "file_path").replace("\\", "/")
        existing = self._open_transactions.get(cleaned_path)
        if existing is None:
            raise KeyError(f"No open edit transaction found for file '{cleaned_path}'")

        updated = TransactionState(
            transaction_id=existing.transaction_id,
            file_path=existing.file_path,
            hypothesis_id=existing.hypothesis_id,
            opened_at_seq=existing.opened_at_seq,
            verified=passed,
            verification_passed=passed,
            status="verified" if passed else "open",
        )
        self._open_transactions[cleaned_path] = updated
        return updated.clone()

    def commit_transaction(
        self,
        file_path: str,
        *,
        require_verified: bool = True,
    ) -> TransactionState:
        """Commit and close an open file-edit transaction."""
        cleaned_path = validate_non_empty_str(file_path, "file_path").replace("\\", "/")
        existing = self._open_transactions.get(cleaned_path)
        if existing is None:
            raise KeyError(f"No open edit transaction found for file '{cleaned_path}'")
        if require_verified and not existing.verified:
            raise ValueError(
                f"Cannot commit unverified edit transaction on '{cleaned_path}'; run verification first"
            )

        committed = TransactionState(
            transaction_id=existing.transaction_id,
            file_path=existing.file_path,
            hypothesis_id=existing.hypothesis_id,
            opened_at_seq=existing.opened_at_seq,
            verified=existing.verified,
            verification_passed=existing.verification_passed,
            status="committed",
        )
        del self._open_transactions[cleaned_path]
        self._completed_transactions.append(committed)
        return committed.clone()

    def abort_transaction(self, file_path: str) -> TransactionState:
        """Abort and close an open file-edit transaction."""
        cleaned_path = validate_non_empty_str(file_path, "file_path").replace("\\", "/")
        existing = self._open_transactions.get(cleaned_path)
        if existing is None:
            raise KeyError(f"No open edit transaction found for file '{cleaned_path}'")

        aborted = TransactionState(
            transaction_id=existing.transaction_id,
            file_path=existing.file_path,
            hypothesis_id=existing.hypothesis_id,
            opened_at_seq=existing.opened_at_seq,
            verified=False,
            verification_passed=existing.verification_passed,
            status="aborted",
        )
        del self._open_transactions[cleaned_path]
        self._completed_transactions.append(aborted)
        return aborted.clone()

    def register_pending_tool_plan(
        self,
        plan_id: str,
        steps: Sequence[str],
        *,
        description: str = "",
        hypothesis_id: str | None = None,
    ) -> PendingToolPlan:
        """Register a multi-step tool execution plan that blocks non-emergency compaction."""
        cleaned_id = validate_non_empty_str(plan_id, "plan_id")
        if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence) or len(steps) == 0:
            raise ValueError("steps must be a non-empty sequence of step strings")
        normalized_steps = tuple(validate_non_empty_str(step, "step") for step in steps)
        cleaned_hyp = validate_anchor_tag(hypothesis_id) if hypothesis_id is not None else None
        if cleaned_hyp is not None and cleaned_hyp not in self._active_hypotheses:
            self._active_hypotheses[cleaned_hyp] = description or f"Tool plan {cleaned_id}"

        plan = PendingToolPlan(
            plan_id=cleaned_id,
            steps=normalized_steps,
            completed_steps=(),
            description=description.strip(),
            hypothesis_id=cleaned_hyp,
        )
        self._pending_plans[cleaned_id] = plan
        return plan.clone()

    def advance_tool_plan(self, plan_id: str) -> PendingToolPlan | None:
        """Mark the next step of a pending tool plan completed; removes plan when finished."""
        cleaned_id = validate_non_empty_str(plan_id, "plan_id")
        plan = self._pending_plans.get(cleaned_id)
        if plan is None:
            raise KeyError(f"Unknown pending tool plan '{cleaned_id}'")
        next_idx = len(plan.completed_steps)
        completed = plan.completed_steps + (plan.steps[next_idx],)
        if len(completed) >= len(plan.steps):
            del self._pending_plans[cleaned_id]
            return None
        updated = PendingToolPlan(
            plan_id=plan.plan_id,
            steps=plan.steps,
            completed_steps=completed,
            description=plan.description,
            hypothesis_id=plan.hypothesis_id,
        )
        self._pending_plans[cleaned_id] = updated
        return updated.clone()

    def complete_tool_plan(self, plan_id: str) -> None:
        """Mark all remaining steps of a pending tool plan completed."""
        cleaned_id = validate_non_empty_str(plan_id, "plan_id")
        if cleaned_id not in self._pending_plans:
            raise KeyError(f"Unknown pending tool plan '{cleaned_id}'")
        del self._pending_plans[cleaned_id]

    def open_transactions(self) -> list[TransactionState]:
        """Return detached copies of all currently open file-edit transactions."""
        return [tx.clone() for tx in self._open_transactions.values()]

    def completed_transactions(self) -> list[TransactionState]:
        """Return detached copies of committed or aborted transactions."""
        return [tx.clone() for tx in self._completed_transactions]

    def pending_tool_plans(self) -> list[PendingToolPlan]:
        """Return detached copies of all in-flight tool plans."""
        return [plan.clone() for plan in self._pending_plans.values()]

    def has_unverified_edits(self) -> bool:
        """Return True if at least one open edit transaction has not passed verification."""
        return any(not tx.verified for tx in self._open_transactions.values())

    def has_blockers(self) -> bool:
        """Return True if open transactions or pending multi-step tool plans are active."""
        return bool(self._open_transactions or self._pending_plans)

    def blocking_reasons(self) -> tuple[str, ...]:
        """Return deterministic human-readable reasons blocking opportunistic compaction."""
        reasons: list[str] = []
        for tx in self._open_transactions.values():
            hyp_suffix = f" (hypothesis={tx.hypothesis_id})" if tx.hypothesis_id else ""
            if tx.verification_passed is False:
                reasons.append(f"failed_verification:{tx.file_path}{hyp_suffix}")
            elif not tx.verified:
                reasons.append(f"unverified_edit:{tx.file_path}{hyp_suffix}")
            else:
                reasons.append(f"uncommitted_transaction:{tx.file_path}{hyp_suffix}")
        for plan in self._pending_plans.values():
            rem = len(plan.remaining_steps)
            reasons.append(f"pending_tool_plan:{plan.plan_id} ({rem} steps remaining)")
        return tuple(reasons)

    def emergency_anchors(self) -> tuple[str, ...]:
        """Compute deterministic anchor tags protecting active hypotheses and open edit files."""
        tags: list[str] = [AnchorTag.SYSTEM.value, AnchorTag.GOAL.value]
        if self._open_transactions:
            tags.append(AnchorTag.ACTIVE_EDIT.value)
        for tx in self._open_transactions.values():
            file_anchor = AnchorTag.file_tag(tx.file_path)
            if file_anchor not in tags:
                tags.append(file_anchor)
            if tx.hypothesis_id:
                hyp_anchor = AnchorTag.hypothesis_tag(tx.hypothesis_id)
                if hyp_anchor not in tags:
                    tags.append(hyp_anchor)
        for hid in self._active_hypotheses:
            hyp_anchor = AnchorTag.hypothesis_tag(hid)
            if hyp_anchor not in tags:
                tags.append(hyp_anchor)
        return tuple(tags)


class CompactionPolicy:
    """Coordinates agent-triggered compact_context calls, PhaseGuard checks, and 85% hard-cap fallback."""

    def __init__(
        self,
        window: WorkingWindow,
        *,
        guard: PhaseGuard | None = None,
        summarizer: SummarizerProtocol | None = None,
        hard_cap_ratio: float = 0.85,
        target_utilization_ratio: float | None = None,
        default_mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
        enable_phase_guard: bool = True,
        enable_auto_hard_cap: bool = True,
        strict_anchors: bool = False,
        preserve_active_anchors_on_fallback: bool = True,
    ) -> None:
        if not isinstance(window, WorkingWindow):
            raise ValueError("window must be a WorkingWindow instance")
        if guard is not None and not isinstance(guard, PhaseGuard):
            raise ValueError("guard must be a PhaseGuard instance")

        validated_cap = validate_ratio(hard_cap_ratio, "hard_cap_ratio")
        if target_utilization_ratio is None:
            resolved_target_ratio = max(1e-9, min(0.60, validated_cap * 0.70))
        else:
            resolved_target_ratio = validate_ratio(
                target_utilization_ratio, "target_utilization_ratio"
            )
            if resolved_target_ratio >= validated_cap:
                raise ValueError(
                    f"target_utilization_ratio ({resolved_target_ratio}) must be < hard_cap_ratio ({validated_cap})"
                )

        self._window = window
        self._guard = guard if guard is not None else PhaseGuard()
        self._summarizer: SummarizerProtocol = (
            summarizer if summarizer is not None else LLMCompactionAdapter()
        )
        self._hard_cap_ratio = validated_cap
        self._target_utilization_ratio = resolved_target_ratio
        self._default_mode = CompactionMode.from_value(default_mode)
        self._enable_phase_guard = bool(enable_phase_guard)
        self._enable_auto_hard_cap = bool(enable_auto_hard_cap)
        self._strict_anchors = bool(strict_anchors)
        self._preserve_active_anchors_on_fallback = bool(preserve_active_anchors_on_fallback)

        self._deferred_request: DeferredCompactionRequest | None = None
        self._results: list[CompactionResult] = []
        self._peak_utilization: float = self._window.utilization
        self._total_entries_ingested: int = self._window.entry_count
        self._total_tokens_ingested: int = self._window.current_tokens

    @property
    def window(self) -> WorkingWindow:
        """Managed active WorkingWindow."""
        return self._window

    @property
    def guard(self) -> PhaseGuard:
        """Associated PhaseGuard tracking edits, plans, and active hypotheses."""
        return self._guard

    @property
    def hard_cap_ratio(self) -> float:
        """Configured safety-net fallback ratio (default 0.85)."""
        return self._hard_cap_ratio

    @property
    def hard_cap_tokens(self) -> int:
        """Exact token threshold at or above which safety-net fallback triggers."""
        return max(1, int(math.ceil(round(self._hard_cap_ratio * self._window.max_tokens, 9))))

    @property
    def post_compaction_target_tokens(self) -> int:
        """Target token ceiling after emergency or safety-net compaction."""
        cap = self.hard_cap_tokens
        desired = max(1, int(round(self._target_utilization_ratio * self._window.max_tokens, 9)))
        if cap > 1:
            return min(desired, cap - 1)
        return 1

    @property
    def target_tokens(self) -> int:
        """Alias for post_compaction_target_tokens."""
        return self.post_compaction_target_tokens

    @property
    def is_hard_cap_breached(self) -> bool:
        """Return True when active window tokens reach or exceed hard_cap_tokens."""
        return self._window.current_tokens >= self.hard_cap_tokens

    @property
    def peak_window_utilization(self) -> float:
        """Maximum window utilization ratio observed across the session in [0.0, 1.0]."""
        return min(1.0, max(self._peak_utilization, self._window.utilization))

    @property
    def total_entries_ingested(self) -> int:
        """Total entries appended through this policy."""
        return self._total_entries_ingested

    @property
    def total_tokens_ingested(self) -> int:
        """Cumulative token count of all entries appended through this policy."""
        return self._total_tokens_ingested

    @property
    def deferred_request(self) -> DeferredCompactionRequest | None:
        """Currently queued deferred compaction request, if any."""
        return self._deferred_request

    def history(self) -> list[CompactionResult]:
        """Return a detached list of all recorded CompactionResult events."""
        return list(self._results)

    @staticmethod
    def get_tool_schema() -> dict[str, Any]:
        """Return a detached JSON-schema tool definition for compact_context."""
        return copy.deepcopy(COMPACT_CONTEXT_TOOL_SCHEMA)

    def handle_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | str,
    ) -> CompactionResult:
        """Validate and dispatch an agent tool call to compact_context."""
        cleaned_name = validate_non_empty_str(tool_name, "tool_name")
        if cleaned_name != "compact_context":
            raise ValueError(f"Unsupported tool '{cleaned_name}'; expected 'compact_context'")

        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON tool arguments: {exc}") from exc
        elif isinstance(arguments, Mapping):
            parsed = dict(arguments)
        else:
            raise ValueError("Tool arguments must be a JSON string or mapping")

        if not isinstance(parsed, Mapping):
            raise ValueError("Tool arguments JSON must decode to an object")

        allowed_keys = {"reason", "keep_anchors", "mode"}
        extra_keys = sorted(set(parsed.keys()) - allowed_keys)
        if extra_keys:
            raise ValueError(f"Unexpected argument(s) for compact_context: {', '.join(extra_keys)}")
        if "reason" not in parsed or "keep_anchors" not in parsed:
            raise ValueError("compact_context requires both 'reason' and 'keep_anchors'")

        return self.compact_context(
            reason=parsed["reason"],
            keep_anchors=parsed["keep_anchors"],
            mode=parsed.get("mode"),
        )

    def append_entry(
        self,
        role: str,
        content: str,
        *,
        entry_id: str | None = None,
        tokens: int | None = None,
        phase: str | None = None,
        anchors: Sequence[str] = (),
        hypothesis_id: str | None = None,
        file_path: str | None = None,
        is_pinned: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[ContextEntry, CompactionResult | None]:
        """Append an entry to the window and enforce the 85% automatic hard-cap fallback."""
        if not isinstance(content, str):
            raise ValueError(f"content must be a string, got {type(content).__name__}")
        prospective_tokens = (
            validate_non_negative_int(tokens, "tokens")
            if tokens is not None
            else self._window.estimate_tokens(content)
        )
        if prospective_tokens > self._window.max_tokens:
            raise ValueError(
                f"Single entry tokens ({prospective_tokens}) exceeds window max_tokens ({self._window.max_tokens})"
            )

        resolved_phase = phase if phase is not None else self._guard.current_phase
        merged_anchors = list(normalize_anchor_sequence(anchors, field_name="anchors"))
        if file_path is not None:
            f_tag = AnchorTag.file_tag(file_path)
            if f_tag not in merged_anchors:
                merged_anchors.append(f_tag)
            open_paths = {tx.file_path for tx in self._guard.open_transactions()}
            norm_path = file_path.strip().replace("\\", "/")
            if norm_path in open_paths and AnchorTag.ACTIVE_EDIT.value not in merged_anchors:
                merged_anchors.append(AnchorTag.ACTIVE_EDIT.value)

        if hypothesis_id is not None and self._enable_phase_guard:
            cleaned_hyp = validate_anchor_tag(hypothesis_id)
            if cleaned_hyp not in self._guard.active_hypotheses():
                desc = content.strip()[:120] or f"Hypothesis {cleaned_hyp}"
                self._guard.register_hypothesis(cleaned_hyp, desc)

        fallback_result: CompactionResult | None = None

        # Proactive pre-append safety compaction if appending would overflow max_tokens.
        if (
            self._enable_auto_hard_cap
            and self._window.entry_count > 0
            and (self._window.current_tokens + prospective_tokens > self._window.max_tokens)
        ):
            if prospective_tokens <= self.target_tokens:
                override_target = self.target_tokens - prospective_tokens
            elif prospective_tokens < self.hard_cap_tokens:
                override_target = (self.hard_cap_tokens - 1) - prospective_tokens
            else:
                override_target = self._window.max_tokens - prospective_tokens
            override_target = min(self.target_tokens, self._window.max_tokens - prospective_tokens, override_target)
            fallback_result = self._execute_fallback_compaction(
                reason="Proactive hard-cap fallback before max_tokens overflow",
                target_tokens=max(0, override_target),
                triggered_by="hard_cap_fallback",
            )

        entry = self._window.append(
            role=role,
            content=content,
            entry_id=entry_id,
            tokens=prospective_tokens,
            phase=resolved_phase,
            anchors=merged_anchors,
            hypothesis_id=hypothesis_id,
            is_pinned=is_pinned,
            metadata=metadata,
        )
        self._total_entries_ingested += 1
        self._total_tokens_ingested += entry.tokens
        self._peak_utilization = max(self._peak_utilization, self._window.utilization)

        # Standard 85% hard-cap safety-net fallback trigger (skipped if pre-append fallback already ran).
        if fallback_result is None and self._enable_auto_hard_cap and self.is_hard_cap_breached:
            fallback_result = self._execute_fallback_compaction(
                reason=(
                    f"Automatic safety-net fallback triggered at "
                    f"{self._window.current_tokens}/{self._window.max_tokens} tokens "
                    f"(>= {self._hard_cap_ratio:.0%} cap)"
                ),
                target_tokens=self.post_compaction_target_tokens,
                triggered_by="hard_cap_fallback",
            )

        return entry, fallback_result

    def compact_context(
        self,
        reason: str,
        keep_anchors: Sequence[str],
        mode: CompactionMode | str | None = None,
    ) -> CompactionResult:
        """Agent-callable opportunistic compaction tool with phase-boundary guard protection."""
        cleaned_reason = validate_non_empty_str(reason, "reason")
        normalized_anchors = normalize_anchor_sequence(keep_anchors, field_name="keep_anchors")
        resolved_mode = (
            CompactionMode.from_value(mode) if mode is not None else self._default_mode
        )

        blockers = self._guard.blocking_reasons() if self._enable_phase_guard else ()
        hard_cap_breached = self.is_hard_cap_breached

        # Guard blocks mid-edit compaction when below the 85% hard emergency budget.
        if blockers and not hard_cap_breached:
            self._deferred_request = DeferredCompactionRequest(
                reason=cleaned_reason,
                keep_anchors=normalized_anchors,
                mode=resolved_mode,
                deferred_at_tokens=self._window.current_tokens,
                deferred_at_utilization=self._window.utilization,
                blocking_reasons=blockers,
            )
            warning_msg = (
                f"PhaseGuard deferred compaction below {self._hard_cap_ratio:.0%} emergency cap: "
                f"{'; '.join(blockers)}"
            )
            deferred_result = CompactionResult(
                status="deferred",
                triggered_by="agent_tool_deferred",
                mode=resolved_mode,
                reason=cleaned_reason,
                compaction_id=None,
                tokens_before=self._window.current_tokens,
                tokens_after=self._window.current_tokens,
                tokens_reclaimed=0,
                keep_anchors=normalized_anchors,
                archived_entry_ids=(),
                retained_entry_ids=self._window.get_entry_ids(),
                summary_entry_id=None,
                unmatched_anchors=(),
                blocking_reasons=blockers,
                warnings=(warning_msg,),
                mid_task_interruption=False,
                ledger_tip_digest=self._window.ledger.tip_digest,
            )
            self._results.append(deferred_result)
            return deferred_result

        # Hard cap is breached while transactions are open -> emergency override with auto-anchoring.
        if blockers and hard_cap_breached:
            merged = list(normalized_anchors)
            if self._preserve_active_anchors_on_fallback and self._enable_phase_guard:
                if self._deferred_request is not None:
                    for deferred_tag in self._deferred_request.keep_anchors:
                        if deferred_tag not in merged:
                            merged.append(deferred_tag)
                for emergency_tag in self._guard.emergency_anchors():
                    if emergency_tag not in merged:
                        merged.append(emergency_tag)
            self._deferred_request = None
            outcome = self._window.compact(
                reason=cleaned_reason,
                keep_anchors=merged,
                mode=resolved_mode,
                target_tokens=self.post_compaction_target_tokens,
                summarizer=self._summarizer,
                strict_anchors=False,
            )
            override_warnings = (
                "Hard cap breached while transactions open; executed emergency override with auto-anchored active state.",
            ) + outcome.warnings
            result = CompactionResult(
                status="compacted",
                triggered_by="emergency_override",
                mode=outcome.mode,
                reason=cleaned_reason,
                compaction_id=outcome.compaction_id,
                tokens_before=outcome.tokens_before,
                tokens_after=outcome.tokens_after,
                tokens_reclaimed=outcome.tokens_reclaimed,
                keep_anchors=tuple(merged),
                archived_entry_ids=outcome.evicted_entry_ids,
                retained_entry_ids=outcome.retained_entry_ids,
                summary_entry_id=outcome.summary_entry_id,
                unmatched_anchors=outcome.unmatched_anchors,
                blocking_reasons=blockers,
                warnings=override_warnings,
                mid_task_interruption=True,
                ledger_tip_digest=outcome.ledger_tip_digest,
            )
            self._results.append(result)
            return result

        # Clean phase boundary with zero open blockers.
        self._deferred_request = None
        interruption = bool(self._guard.blocking_reasons())
        target = (
            self.post_compaction_target_tokens
            if self._window.current_tokens >= self.hard_cap_tokens
            else None
        )
        outcome = self._window.compact(
            reason=cleaned_reason,
            keep_anchors=normalized_anchors,
            mode=resolved_mode,
            target_tokens=target,
            summarizer=self._summarizer,
            strict_anchors=self._strict_anchors,
        )
        result = CompactionResult(
            status="compacted",
            triggered_by="agent_tool",
            mode=outcome.mode,
            reason=cleaned_reason,
            compaction_id=outcome.compaction_id,
            tokens_before=outcome.tokens_before,
            tokens_after=outcome.tokens_after,
            tokens_reclaimed=outcome.tokens_reclaimed,
            keep_anchors=normalized_anchors,
            archived_entry_ids=outcome.evicted_entry_ids,
            retained_entry_ids=outcome.retained_entry_ids,
            summary_entry_id=outcome.summary_entry_id,
            unmatched_anchors=outcome.unmatched_anchors,
            blocking_reasons=(),
            warnings=outcome.warnings,
            mid_task_interruption=interruption,
            ledger_tip_digest=outcome.ledger_tip_digest,
        )
        self._results.append(result)
        return result

    def flush_deferred_compaction(self) -> CompactionResult | None:
        """Execute a previously deferred compaction request once all PhaseGuard blockers clear."""
        if self._deferred_request is None:
            return None
        if self._enable_phase_guard and self._guard.has_blockers():
            return None

        req = self._deferred_request
        self._deferred_request = None
        target = (
            self.post_compaction_target_tokens
            if self._window.current_tokens >= self.hard_cap_tokens
            else None
        )
        outcome = self._window.compact(
            reason=req.reason,
            keep_anchors=req.keep_anchors,
            mode=req.mode,
            target_tokens=target,
            summarizer=self._summarizer,
            strict_anchors=False,
        )
        result = CompactionResult(
            status="compacted",
            triggered_by="deferred_flush",
            mode=outcome.mode,
            reason=req.reason,
            compaction_id=outcome.compaction_id,
            tokens_before=outcome.tokens_before,
            tokens_after=outcome.tokens_after,
            tokens_reclaimed=outcome.tokens_reclaimed,
            keep_anchors=req.keep_anchors,
            archived_entry_ids=outcome.evicted_entry_ids,
            retained_entry_ids=outcome.retained_entry_ids,
            summary_entry_id=outcome.summary_entry_id,
            unmatched_anchors=outcome.unmatched_anchors,
            blocking_reasons=(),
            warnings=outcome.warnings,
            mid_task_interruption=False,
            ledger_tip_digest=outcome.ledger_tip_digest,
        )
        self._results.append(result)
        return result

    def verify_and_commit(
        self,
        file_path: str,
        passed: bool,
        *,
        flush_deferred: bool = True,
    ) -> tuple[TransactionState, CompactionResult | None]:
        """Record verification for file_path, commit if passed, and optionally flush deferred compaction."""
        tx = self._guard.record_verification(file_path, passed)
        if not passed:
            return tx, None
        committed = self._guard.commit_transaction(file_path)
        flushed = self.flush_deferred_compaction() if flush_deferred else None
        return committed, flushed

    def on_phase_transition(
        self,
        new_phase: str,
        *,
        flush_deferred: bool = True,
    ) -> CompactionResult | None:
        """Advance PhaseGuard to new_phase and optionally execute any queued deferred compaction."""
        self._guard.set_phase(new_phase)
        if flush_deferred:
            return self.flush_deferred_compaction()
        return None

    def _execute_fallback_compaction(
        self,
        *,
        reason: str,
        target_tokens: int,
        triggered_by: str,
    ) -> CompactionResult:
        blockers = self._guard.blocking_reasons()
        has_open_work = bool(blockers)
        fallback_anchors: tuple[str, ...]
        if self._preserve_active_anchors_on_fallback and self._enable_phase_guard:
            merged_fallback: list[str] = []
            if self._deferred_request is not None:
                for deferred_tag in self._deferred_request.keep_anchors:
                    if deferred_tag not in merged_fallback:
                        merged_fallback.append(deferred_tag)
            for emergency_tag in self._guard.emergency_anchors():
                if emergency_tag not in merged_fallback:
                    merged_fallback.append(emergency_tag)
            fallback_anchors = tuple(merged_fallback)
            mode = self._default_mode
        else:
            # Fixed-threshold baseline behavior: blind sliding-window cut with only pinned entries retained.
            fallback_anchors = ()
            mode = CompactionMode.SLIDING_WINDOW_ANCHORS

        self._deferred_request = None
        outcome = self._window.compact(
            reason=reason,
            keep_anchors=fallback_anchors,
            mode=mode,
            target_tokens=target_tokens,
            summarizer=self._summarizer,
            strict_anchors=False,
        )
        warnings = list(outcome.warnings)
        if has_open_work:
            warnings.insert(
                0,
                f"Fallback compaction executed with open work ({'; '.join(blockers)}).",
            )
        result = CompactionResult(
            status="compacted",
            triggered_by=triggered_by,
            mode=outcome.mode,
            reason=reason,
            compaction_id=outcome.compaction_id,
            tokens_before=outcome.tokens_before,
            tokens_after=outcome.tokens_after,
            tokens_reclaimed=outcome.tokens_reclaimed,
            keep_anchors=fallback_anchors,
            archived_entry_ids=outcome.evicted_entry_ids,
            retained_entry_ids=outcome.retained_entry_ids,
            summary_entry_id=outcome.summary_entry_id,
            unmatched_anchors=outcome.unmatched_anchors,
            blocking_reasons=blockers,
            warnings=tuple(warnings),
            mid_task_interruption=has_open_work,
            ledger_tip_digest=outcome.ledger_tip_digest,
        )
        self._results.append(result)
        return result
