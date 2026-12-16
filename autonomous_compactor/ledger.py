"""Immutable archive ledger and active working window with dual compaction modes."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import re
from typing import Any, Callable, Mapping, Protocol, Sequence


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_ANCHOR_TAG_PATTERN = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")
_GENESIS_DIGEST = "0" * 64


def validate_positive_int(value: Any, name: str) -> int:
    """Validate that value is a finite positive integer and not a boolean."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a positive integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def validate_non_negative_int(value: Any, name: str) -> int:
    """Validate that value is a finite non-negative integer and not a boolean."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def validate_ratio(
    value: Any,
    name: str,
    *,
    min_exclusive: float = 0.0,
    max_inclusive: float = 1.0,
) -> float:
    """Validate that value is a finite float in (min_exclusive, max_inclusive]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric):
        raise ValueError(f"{name} must be finite, got {value}")
    if numeric <= min_exclusive or numeric > max_inclusive:
        raise ValueError(
            f"{name} must satisfy {min_exclusive} < {name} <= {max_inclusive}, got {numeric}"
        )
    return numeric


def validate_non_empty_str(value: Any, name: str) -> str:
    """Validate that value is a non-empty string after stripping whitespace."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must be a non-empty string")
    return cleaned


def validate_anchor_tag(tag: Any) -> str:
    """Validate and normalize a single anchor tag string."""
    if isinstance(tag, AnchorTag):
        return tag.value
    if not isinstance(tag, str):
        raise ValueError(f"Anchor tag must be a string, got {type(tag).__name__}")
    cleaned = tag.strip()
    if not cleaned:
        raise ValueError("Anchor tag cannot be empty or whitespace")
    if not _ANCHOR_TAG_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid anchor tag '{tag}': only alphanumeric characters and _.:/- are allowed"
        )
    return cleaned


def normalize_anchor_sequence(anchors: Any, *, field_name: str = "anchors") -> tuple[str, ...]:
    """Validate and deduplicate a sequence of anchor tags while preserving order."""
    if isinstance(anchors, (str, bytes)):
        raise ValueError(f"{field_name} must be a sequence of anchor tag strings, not a bare string")
    if not isinstance(anchors, Sequence) and not hasattr(anchors, "__iter__"):
        raise ValueError(f"{field_name} must be an iterable of anchor tag strings")
    if isinstance(anchors, (set, frozenset)):
        # Sort sets explicitly to preserve deterministic ordering across PYTHONHASHSEED runs.
        raw_items = sorted(str(item) if isinstance(item, str) else item for item in anchors)
    else:
        raw_items = list(anchors)

    seen: dict[str, None] = {}
    for item in raw_items:
        normalized = validate_anchor_tag(item)
        if normalized not in seen:
            seen[normalized] = None
    return tuple(seen.keys())


def estimate_tokens(text: str) -> int:
    """Deterministically estimate subword token count for a text payload."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not text.strip():
        return 1
    pieces = _TOKEN_PATTERN.findall(text)
    if not pieces:
        return 1
    total = 0
    for piece in pieces:
        # Approximate BPE subword splitting for long identifiers and literals.
        total += 1 + max(0, (len(piece) - 1) // 6)
    return max(1, total)


class CompactionMode(str, Enum):
    """Supported context compaction strategies."""

    SLIDING_WINDOW_ANCHORS = "sliding_window_anchors"
    SUMMARY_BLOCK_REPLACEMENT = "summary_block_replacement"

    @classmethod
    def from_value(cls, value: "CompactionMode | str") -> "CompactionMode":
        """Resolve a CompactionMode from an enum member or string literal."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"mode must be a CompactionMode or str, got {type(value).__name__}")
        cleaned = value.strip()
        for member in cls:
            if member.value == cleaned:
                return member
        valid = ", ".join(m.value for m in cls)
        raise ValueError(f"Unsupported compaction mode '{value}'. Expected one of: {valid}")


class AnchorTag(str, Enum):
    """Standard semantic anchor tags used for context retention."""

    SYSTEM = "system"
    GOAL = "goal"
    HYPOTHESIS = "hypothesis"
    ACTIVE_EDIT = "active_edit"
    VERIFICATION = "verification"
    DECISION = "decision"
    SUMMARY = "compaction_summary"

    @classmethod
    def hypothesis_tag(cls, hypothesis_id: str) -> str:
        """Build a scoped hypothesis anchor tag."""
        cleaned = validate_anchor_tag(hypothesis_id)
        return f"hypothesis:{cleaned}"

    @classmethod
    def file_tag(cls, file_path: str) -> str:
        """Build a scoped file edit anchor tag bounded to <= 128 characters."""
        cleaned = validate_non_empty_str(file_path, "file_path").replace("\\", "/")
        sanitized = re.sub(r"[^A-Za-z0-9_.:/-]", "_", cleaned)
        candidate = f"file:{sanitized}"
        if len(candidate) > 128:
            digest12 = hashlib.sha256(sanitized.encode("utf-8")).hexdigest()[:12]
            tail = sanitized[-96:].lstrip("/") or "path"
            candidate = f"file:{tail}:{digest12}"
        return validate_anchor_tag(candidate)


class SummarizerProtocol(Protocol):
    """Protocol implemented by deterministic and live LLM compaction summarizers."""

    def summarize(
        self,
        entries: Sequence["ContextEntry"],
        *,
        reason: str,
        keep_anchors: Sequence[str],
        max_summary_tokens: int = 120,
    ) -> str:
        """Synthesize a structured compaction summary block for compressed entries."""


@dataclass(frozen=True)
class ContextEntry:
    """Immutable representation of a single conversation, tool, or summary entry."""

    entry_id: str
    seq: int
    role: str
    content: str
    tokens: int
    phase: str = "general"
    anchors: tuple[str, ...] = ()
    hypothesis_id: str | None = None
    is_pinned: bool = False
    is_summary: bool = False
    archived_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cleaned_id = validate_non_empty_str(self.entry_id, "entry_id")
        validate_positive_int(self.seq, "seq")
        cleaned_role = validate_non_empty_str(self.role, "role")
        if not isinstance(self.content, str):
            raise ValueError(f"content must be a string, got {type(self.content).__name__}")
        validate_non_negative_int(self.tokens, "tokens")
        cleaned_phase = validate_non_empty_str(self.phase, "phase")
        normalized_anchors = normalize_anchor_sequence(self.anchors, field_name="anchors")

        cleaned_hyp: str | None = None
        if self.hypothesis_id is not None:
            cleaned_hyp = validate_anchor_tag(self.hypothesis_id)
            hyp_tags = [AnchorTag.HYPOTHESIS.value, AnchorTag.hypothesis_tag(cleaned_hyp)]
            merged = list(normalized_anchors)
            for htag in hyp_tags:
                if htag not in merged:
                    merged.append(htag)
            normalized_anchors = tuple(merged)

        if not isinstance(self.is_pinned, bool):
            raise ValueError("is_pinned must be a bool")
        if not isinstance(self.is_summary, bool):
            raise ValueError("is_summary must be a bool")

        if isinstance(self.archived_refs, (str, bytes)):
            raise ValueError("archived_refs must be a sequence of entry_id strings")
        normalized_refs = tuple(
            validate_non_empty_str(ref, "archived_ref") for ref in self.archived_refs
        )

        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        copied_meta = copy.deepcopy(dict(self.metadata))

        object.__setattr__(self, "entry_id", cleaned_id)
        object.__setattr__(self, "role", cleaned_role)
        object.__setattr__(self, "phase", cleaned_phase)
        object.__setattr__(self, "anchors", normalized_anchors)
        object.__setattr__(self, "hypothesis_id", cleaned_hyp)
        object.__setattr__(self, "archived_refs", normalized_refs)
        object.__setattr__(self, "metadata", copied_meta)

    def clone(self) -> "ContextEntry":
        """Return a detached defensive copy of this ContextEntry."""
        return ContextEntry(
            entry_id=self.entry_id,
            seq=self.seq,
            role=self.role,
            content=self.content,
            tokens=self.tokens,
            phase=self.phase,
            anchors=self.anchors,
            hypothesis_id=self.hypothesis_id,
            is_pinned=self.is_pinned,
            is_summary=self.is_summary,
            archived_refs=self.archived_refs,
            metadata=copy.deepcopy(self.metadata),
        )

    def matches_any_anchor(self, requested_anchors: Sequence[str]) -> bool:
        """Check whether this entry matches any requested anchor or hypothesis ID."""
        if not requested_anchors:
            return False
        entry_set = set(self.anchors)
        for req in requested_anchors:
            if req in entry_set:
                return True
            if self.hypothesis_id is not None and req == self.hypothesis_id:
                return True
        return False

    def canonical_payload(self) -> dict[str, Any]:
        """Return canonical serializable representation used for SHA-256 hashing."""
        return {
            "entry_id": self.entry_id,
            "seq": self.seq,
            "role": self.role,
            "content": self.content,
            "tokens": self.tokens,
            "phase": self.phase,
            "anchors": list(self.anchors),
            "hypothesis_id": self.hypothesis_id,
            "is_pinned": self.is_pinned,
            "is_summary": self.is_summary,
            "archived_refs": list(self.archived_refs),
            "metadata": copy.deepcopy(self.metadata),
        }

    def compute_content_digest(self) -> str:
        """Compute deterministic SHA-256 content digest over canonical JSON."""
        serialized = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return a detached dictionary snapshot of this ContextEntry."""
        payload = self.canonical_payload()
        payload["content_digest"] = self.compute_content_digest()
        return payload


@dataclass(frozen=True)
class ArchivedRecord:
    """Append-only ledger record wrapping a ContextEntry with hash-chain integrity."""

    ledger_index: int
    entry: ContextEntry
    content_digest: str
    prev_chain_digest: str
    chain_digest: str
    evicted_by_compaction: str | None = None

    def clone(self) -> "ArchivedRecord":
        """Return a detached defensive copy of this ArchivedRecord."""
        return ArchivedRecord(
            ledger_index=self.ledger_index,
            entry=self.entry.clone(),
            content_digest=self.content_digest,
            prev_chain_digest=self.prev_chain_digest,
            chain_digest=self.chain_digest,
            evicted_by_compaction=self.evicted_by_compaction,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a detached dictionary."""
        return {
            "ledger_index": self.ledger_index,
            "entry": self.entry.to_dict(),
            "content_digest": self.content_digest,
            "prev_chain_digest": self.prev_chain_digest,
            "chain_digest": self.chain_digest,
            "evicted_by_compaction": self.evicted_by_compaction,
        }


@dataclass(frozen=True)
class CompactionArchiveEvent:
    """Immutable audit record of a window compaction operation."""

    compaction_id: str
    mode: CompactionMode
    reason: str
    keep_anchors: tuple[str, ...]
    evicted_entry_ids: tuple[str, ...]
    retained_entry_ids: tuple[str, ...]
    summary_entry_id: str | None
    tokens_before: int
    tokens_after: int
    ledger_tip_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Return a detached dictionary representation of this compaction event."""
        return {
            "compaction_id": self.compaction_id,
            "mode": self.mode.value,
            "reason": self.reason,
            "keep_anchors": list(self.keep_anchors),
            "evicted_entry_ids": list(self.evicted_entry_ids),
            "retained_entry_ids": list(self.retained_entry_ids),
            "summary_entry_id": self.summary_entry_id,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "ledger_tip_digest": self.ledger_tip_digest,
        }


class ImmutableArchiveLedger:
    """Append-only hash-chained ledger storing every conversation and summary entry."""

    def __init__(self) -> None:
        self._records: list[ArchivedRecord] = []
        self._id_to_index: dict[str, int] = {}
        self._evicted_by: dict[str, str] = {}
        self._compaction_events: list[CompactionArchiveEvent] = []
        self._next_seq: int = 1

    @property
    def size(self) -> int:
        """Total number of entries stored in the immutable archive ledger."""
        return len(self._records)

    @property
    def next_seq(self) -> int:
        """Next monotonic sequence number to assign."""
        return self._next_seq

    @property
    def tip_digest(self) -> str:
        """Return current SHA-256 chain tip digest (or genesis digest if empty)."""
        if not self._records:
            return _GENESIS_DIGEST
        return self._records[-1].chain_digest

    def contains(self, entry_id: str) -> bool:
        """Return True if entry_id already exists in the ledger."""
        return entry_id in self._id_to_index

    def allocate_seq(self) -> int:
        """Allocate and return the next monotonic sequence integer."""
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def append(self, entry: ContextEntry) -> ArchivedRecord:
        """Append a ContextEntry to the ledger and extend the SHA-256 hash chain."""
        if not isinstance(entry, ContextEntry):
            raise ValueError(f"Expected ContextEntry, got {type(entry).__name__}")
        if entry.entry_id in self._id_to_index:
            raise ValueError(f"Duplicate entry_id '{entry.entry_id}' rejected by ledger")
        if self._records and entry.seq <= self._records[-1].entry.seq:
            raise ValueError(
                f"Entry seq {entry.seq} must be strictly greater than previous seq "
                f"{self._records[-1].entry.seq}"
            )
        if entry.seq >= self._next_seq:
            self._next_seq = entry.seq + 1

        stored_entry = entry.clone()
        content_digest = stored_entry.compute_content_digest()
        prev_digest = self.tip_digest
        chain_digest = hashlib.sha256(
            f"{prev_digest}:{content_digest}".encode("utf-8")
        ).hexdigest()
        ledger_index = len(self._records)

        record = ArchivedRecord(
            ledger_index=ledger_index,
            entry=stored_entry,
            content_digest=content_digest,
            prev_chain_digest=prev_digest,
            chain_digest=chain_digest,
            evicted_by_compaction=None,
        )
        self._records.append(record)
        self._id_to_index[stored_entry.entry_id] = ledger_index
        return record.clone()

    def record_compaction_event(
        self,
        *,
        compaction_id: str,
        mode: CompactionMode,
        reason: str,
        keep_anchors: Sequence[str],
        evicted_entry_ids: Sequence[str],
        retained_entry_ids: Sequence[str],
        summary_entry_id: str | None,
        tokens_before: int,
        tokens_after: int,
    ) -> CompactionArchiveEvent:
        """Record an immutable compaction event and tag evicted entry IDs."""
        cleaned_id = validate_non_empty_str(compaction_id, "compaction_id")
        resolved_mode = CompactionMode.from_value(mode)
        cleaned_reason = validate_non_empty_str(reason, "reason")
        normalized_anchors = normalize_anchor_sequence(keep_anchors, field_name="keep_anchors")

        evicted_tuple = tuple(validate_non_empty_str(eid, "evicted_entry_id") for eid in evicted_entry_ids)
        retained_tuple = tuple(validate_non_empty_str(eid, "retained_entry_id") for eid in retained_entry_ids)

        for eid in evicted_tuple:
            if eid not in self._id_to_index:
                raise KeyError(f"Cannot mark unknown entry_id '{eid}' as evicted")
            if eid not in self._evicted_by:
                self._evicted_by[eid] = cleaned_id

        event = CompactionArchiveEvent(
            compaction_id=cleaned_id,
            mode=resolved_mode,
            reason=cleaned_reason,
            keep_anchors=normalized_anchors,
            evicted_entry_ids=evicted_tuple,
            retained_entry_ids=retained_tuple,
            summary_entry_id=summary_entry_id,
            tokens_before=validate_non_negative_int(tokens_before, "tokens_before"),
            tokens_after=validate_non_negative_int(tokens_after, "tokens_after"),
            ledger_tip_digest=self.tip_digest,
        )
        self._compaction_events.append(event)
        return event

    def _hydrate_record(self, record: ArchivedRecord) -> ArchivedRecord:
        evicted_by = self._evicted_by.get(record.entry.entry_id)
        return ArchivedRecord(
            ledger_index=record.ledger_index,
            entry=record.entry.clone(),
            content_digest=record.content_digest,
            prev_chain_digest=record.prev_chain_digest,
            chain_digest=record.chain_digest,
            evicted_by_compaction=evicted_by,
        )

    def get_by_id(self, entry_id: str) -> ContextEntry:
        """Retrieve a detached copy of an entry by entry_id; raises KeyError if missing."""
        cleaned = validate_non_empty_str(entry_id, "entry_id")
        idx = self._id_to_index.get(cleaned)
        if idx is None:
            raise KeyError(f"Entry '{cleaned}' not found in archive ledger")
        return self._records[idx].entry.clone()

    def get_record(self, entry_id: str) -> ArchivedRecord:
        """Retrieve a detached copy of the full ArchivedRecord by entry_id."""
        cleaned = validate_non_empty_str(entry_id, "entry_id")
        idx = self._id_to_index.get(cleaned)
        if idx is None:
            raise KeyError(f"Entry '{cleaned}' not found in archive ledger")
        return self._hydrate_record(self._records[idx])

    def query_by_anchor(self, anchor: str) -> list[ContextEntry]:
        """Retrieve all archived entries matching an anchor tag in chronological order."""
        normalized = validate_anchor_tag(anchor)
        return [
            rec.entry.clone()
            for rec in self._records
            if rec.entry.matches_any_anchor((normalized,))
        ]

    def query_by_hypothesis(self, hypothesis_id: str) -> list[ContextEntry]:
        """Retrieve all entries associated with a specific hypothesis_id."""
        cleaned = validate_anchor_tag(hypothesis_id)
        hyp_anchor = AnchorTag.hypothesis_tag(cleaned)
        return [
            rec.entry.clone()
            for rec in self._records
            if rec.entry.hypothesis_id == cleaned or hyp_anchor in rec.entry.anchors
        ]

    def query_by_range(self, start_seq: int, end_seq: int) -> list[ContextEntry]:
        """Retrieve entries with seq in [start_seq, end_seq] inclusive."""
        validate_positive_int(start_seq, "start_seq")
        validate_positive_int(end_seq, "end_seq")
        if end_seq < start_seq:
            raise ValueError(f"end_seq ({end_seq}) must be >= start_seq ({start_seq})")
        return [
            rec.entry.clone()
            for rec in self._records
            if start_seq <= rec.entry.seq <= end_seq
        ]

    def list_entries(self) -> list[ContextEntry]:
        """Return detached copies of all archived ContextEntry records in order."""
        return [rec.entry.clone() for rec in self._records]

    def list_records(self) -> list[ArchivedRecord]:
        """Return detached copies of all ArchivedRecord entries in order."""
        return [self._hydrate_record(rec) for rec in self._records]

    def list_evicted_entries(self) -> list[ContextEntry]:
        """Return detached copies of all entries evicted from the working window."""
        return [
            rec.entry.clone()
            for rec in self._records
            if rec.entry.entry_id in self._evicted_by
        ]

    def list_compaction_events(self) -> list[CompactionArchiveEvent]:
        """Return a detached list of recorded CompactionArchiveEvent records."""
        return list(self._compaction_events)

    def verify_integrity(self) -> bool:
        """Recompute all content and chain SHA-256 digests and verify ledger ordering."""
        prev_digest = _GENESIS_DIGEST
        prev_seq = 0
        for idx, rec in enumerate(self._records):
            if rec.ledger_index != idx:
                return False
            if rec.entry.seq <= prev_seq:
                return False
            expected_content = rec.entry.compute_content_digest()
            if rec.content_digest != expected_content:
                return False
            if rec.prev_chain_digest != prev_digest:
                return False
            expected_chain = hashlib.sha256(
                f"{prev_digest}:{expected_content}".encode("utf-8")
            ).hexdigest()
            if rec.chain_digest != expected_chain:
                return False
            if self._id_to_index.get(rec.entry.entry_id) != idx:
                return False
            prev_digest = rec.chain_digest
            prev_seq = rec.entry.seq
        return True


@dataclass(frozen=True)
class WindowCompactionOutcome:
    """Internal outcome returned by WorkingWindow.compact."""

    compaction_id: str
    mode: CompactionMode
    tokens_before: int
    tokens_after: int
    tokens_reclaimed: int
    evicted_entry_ids: tuple[str, ...]
    retained_entry_ids: tuple[str, ...]
    summary_entry_id: str | None
    unmatched_anchors: tuple[str, ...]
    ledger_tip_digest: str
    warnings: tuple[str, ...] = ()


def _fallback_structured_summary(
    entries: Sequence[ContextEntry],
    *,
    reason: str,
    keep_anchors: Sequence[str],
    max_summary_tokens: int,
) -> str:
    """Built-in deterministic fallback summary formatter when no custom summarizer is supplied."""
    entry_ids = [e.entry_id for e in entries]
    phases: list[str] = []
    hypotheses: list[str] = []
    outcomes: list[str] = []
    for entry in entries:
        if entry.phase not in phases:
            phases.append(entry.phase)
        if entry.hypothesis_id and entry.hypothesis_id not in hypotheses:
            hypotheses.append(entry.hypothesis_id)
        snippet = " ".join(entry.content.strip().split())
        if len(snippet) > 72:
            snippet = snippet[:69] + "..."
        if entry.role in ("assistant", "summary") or AnchorTag.DECISION.value in entry.anchors:
            outcomes.append(f"{entry.entry_id}({entry.phase}): {snippet}")

    if not outcomes and entries:
        first_snip = " ".join(entries[0].content.strip().split())[:60]
        last_snip = " ".join(entries[-1].content.strip().split())[:60]
        outcomes.append(f"{entries[0].entry_id}: {first_snip}")
        if len(entries) > 1:
            outcomes.append(f"{entries[-1].entry_id}: {last_snip}")

    original_tokens = sum(e.tokens for e in entries)
    lines = [
        f"[COMPACTION SUMMARY] reason={reason}",
        f"phases={','.join(phases)} | compressed_entries={len(entries)} | original_tokens={original_tokens}",
        f"archived_refs={','.join(entry_ids[:10])}" + ("..." if len(entry_ids) > 10 else ""),
    ]
    if hypotheses:
        lines.append(f"hypotheses={','.join(hypotheses)}")
    if keep_anchors:
        lines.append(f"preserved_anchors={','.join(keep_anchors)}")
    for item in outcomes[:4]:
        candidate = "\n".join(lines + [f"outcome: {item}"])
        if estimate_tokens(candidate) <= max_summary_tokens:
            lines.append(f"outcome: {item}")

    summary = "\n".join(lines)
    if estimate_tokens(summary) > max_summary_tokens:
        if max_summary_tokens <= 1:
            return "SUM"
        if max_summary_tokens == 2:
            return "SUM OK"
        words = summary.split()
        trimmed: list[str] = []
        for word in words:
            trial = " ".join(trimmed + [word]) if trimmed else word
            if estimate_tokens(trial) > max_summary_tokens:
                break
            trimmed.append(word)
        summary = " ".join(trimmed) if trimmed else "SUM"
    return summary


class WorkingWindow:
    """Manages active prompt context entries bounded by max_tokens and backed by a ledger."""

    def __init__(
        self,
        max_tokens: int,
        *,
        ledger: ImmutableArchiveLedger | None = None,
        default_tail_entries: int = 4,
        token_estimator: Callable[[str], int] = estimate_tokens,
    ) -> None:
        self._max_tokens = validate_positive_int(max_tokens, "max_tokens")
        self._default_tail_entries = validate_non_negative_int(
            default_tail_entries, "default_tail_entries"
        )
        if ledger is not None and not isinstance(ledger, ImmutableArchiveLedger):
            raise ValueError("ledger must be an ImmutableArchiveLedger instance")
        self._ledger = ledger if ledger is not None else ImmutableArchiveLedger()
        self._token_estimator = token_estimator
        self._active_entries: list[ContextEntry] = []
        self._compaction_seq: int = 0
        self._auto_entry_seq: int = 0

    @property
    def max_tokens(self) -> int:
        """Configured maximum token budget of the active working window."""
        return self._max_tokens

    @property
    def default_tail_entries(self) -> int:
        """Default number of recent entries retained in the sliding tail."""
        return self._default_tail_entries

    @property
    def ledger(self) -> ImmutableArchiveLedger:
        """Underlying immutable archive ledger."""
        return self._ledger

    @property
    def current_tokens(self) -> int:
        """Exact sum of tokens across currently active window entries."""
        return sum(entry.tokens for entry in self._active_entries)

    @property
    def utilization(self) -> float:
        """Current active window utilization ratio (current_tokens / max_tokens)."""
        return self.current_tokens / self._max_tokens

    @property
    def entry_count(self) -> int:
        """Number of entries currently active in the working window."""
        return len(self._active_entries)

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text using this window's configured token_estimator."""
        if not isinstance(text, str):
            raise ValueError(f"text must be a string, got {type(text).__name__}")
        estimated = self._token_estimator(text)
        return validate_non_negative_int(estimated, "estimated_tokens")

    def get_entries(self) -> list[ContextEntry]:
        """Return detached defensive copies of all active ContextEntry objects."""
        return [entry.clone() for entry in self._active_entries]

    def get_entry_ids(self) -> tuple[str, ...]:
        """Return tuple of currently active entry IDs in chronological order."""
        return tuple(entry.entry_id for entry in self._active_entries)

    def has_anchor(self, anchor: str) -> bool:
        """Return True if at least one active entry carries the given anchor tag."""
        normalized = validate_anchor_tag(anchor)
        return any(entry.matches_any_anchor((normalized,)) for entry in self._active_entries)

    def has_hypothesis(self, hypothesis_id: str) -> bool:
        """Return True if an active entry retains the specified hypothesis_id."""
        cleaned = validate_anchor_tag(hypothesis_id)
        hyp_tag = AnchorTag.hypothesis_tag(cleaned)
        for entry in self._active_entries:
            if entry.hypothesis_id == cleaned or hyp_tag in entry.anchors:
                return True
            if entry.is_summary and f"hypothesis:{cleaned}" in entry.anchors:
                return True
        return False

    def to_prompt_messages(self) -> list[dict[str, Any]]:
        """Export active entries as detached LLM prompt message dicts."""
        return [
            {
                "entry_id": entry.entry_id,
                "role": "system" if entry.role == "summary" else entry.role,
                "content": entry.content,
                "tokens": entry.tokens,
                "phase": entry.phase,
                "anchors": list(entry.anchors),
            }
            for entry in self._active_entries
        ]

    def append(
        self,
        role: str,
        content: str,
        *,
        entry_id: str | None = None,
        tokens: int | None = None,
        phase: str = "general",
        anchors: Sequence[str] = (),
        hypothesis_id: str | None = None,
        is_pinned: bool = False,
        metadata: Mapping[str, Any] | None = None,
        enforce_budget: bool = False,
    ) -> ContextEntry:
        """Create, validate, archive, and activate a new ContextEntry."""
        if not isinstance(content, str):
            raise ValueError(f"content must be a string, got {type(content).__name__}")
        resolved_tokens = (
            validate_non_negative_int(tokens, "tokens")
            if tokens is not None
            else self.estimate_tokens(content)
        )
        if resolved_tokens > self._max_tokens:
            raise ValueError(
                f"Single entry token count ({resolved_tokens}) exceeds max_tokens ({self._max_tokens})"
            )
        if enforce_budget and (self.current_tokens + resolved_tokens > self._max_tokens):
            raise ValueError(
                f"Appending entry ({resolved_tokens} tokens) would exceed max_tokens "
                f"({self.current_tokens + resolved_tokens} > {self._max_tokens})"
            )

        if entry_id is None:
            self._auto_entry_seq += 1
            while self._ledger.contains(f"entry-{self._auto_entry_seq:04d}"):
                self._auto_entry_seq += 1
            resolved_id = f"entry-{self._auto_entry_seq:04d}"
        else:
            resolved_id = validate_non_empty_str(entry_id, "entry_id")

        if self._ledger.contains(resolved_id):
            raise ValueError(f"Duplicate entry_id '{resolved_id}' already exists")

        seq = self._ledger.allocate_seq()
        entry = ContextEntry(
            entry_id=resolved_id,
            seq=seq,
            role=role,
            content=content,
            tokens=resolved_tokens,
            phase=phase,
            anchors=normalize_anchor_sequence(anchors, field_name="anchors"),
            hypothesis_id=hypothesis_id,
            is_pinned=is_pinned,
            is_summary=False,
            archived_refs=(),
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._ledger.append(entry)
        self._active_entries.append(entry)
        return entry.clone()

    def compact(
        self,
        *,
        reason: str,
        keep_anchors: Sequence[str] = (),
        mode: CompactionMode | str = CompactionMode.SLIDING_WINDOW_ANCHORS,
        tail_entries: int | None = None,
        target_tokens: int | None = None,
        summarizer: SummarizerProtocol | None = None,
        strict_anchors: bool = False,
    ) -> WindowCompactionOutcome:
        """Compact active working window using a single-pass bounded partition."""
        cleaned_reason = validate_non_empty_str(reason, "reason")
        normalized_anchors = normalize_anchor_sequence(keep_anchors, field_name="keep_anchors")
        resolved_mode = CompactionMode.from_value(mode)
        resolved_tail = (
            validate_non_negative_int(tail_entries, "tail_entries")
            if tail_entries is not None
            else self._default_tail_entries
        )
        if target_tokens is not None:
            validate_non_negative_int(target_tokens, "target_tokens")

        pre_entries = list(self._active_entries)
        unmatched: list[str] = []
        for req_anchor in normalized_anchors:
            if not any(e.matches_any_anchor((req_anchor,)) for e in pre_entries):
                unmatched.append(req_anchor)

        if strict_anchors and unmatched:
            raise ValueError(
                f"Unknown or inactive anchor tag(s) requested in strict mode: {', '.join(unmatched)}"
            )

        warnings: list[str] = []
        if unmatched:
            warnings.append(f"Requested anchor(s) had no active matches: {', '.join(unmatched)}")

        tokens_before = sum(e.tokens for e in pre_entries)
        self._compaction_seq += 1
        compaction_id = f"cmp-{self._compaction_seq:04d}"

        if not pre_entries:
            return WindowCompactionOutcome(
                compaction_id=compaction_id,
                mode=resolved_mode,
                tokens_before=0,
                tokens_after=0,
                tokens_reclaimed=0,
                evicted_entry_ids=(),
                retained_entry_ids=(),
                summary_entry_id=None,
                unmatched_anchors=tuple(unmatched),
                ledger_tip_digest=self._ledger.tip_digest,
                warnings=tuple(warnings),
            )

        effective_cap = (
            min(self._max_tokens, tokens_before)
            if target_tokens is None
            else min(self._max_tokens, target_tokens, tokens_before)
        )

        # Step 1: Initial chronological partition of retained vs evicted pre-compaction entries.
        total_count = len(pre_entries)
        tail_start_idx = max(0, total_count - resolved_tail)

        evicted_ids_set: set[str] = set()
        for idx, entry in enumerate(pre_entries):
            is_protected = entry.is_pinned or entry.matches_any_anchor(normalized_anchors)
            if not is_protected and idx < tail_start_idx:
                evicted_ids_set.add(entry.entry_id)

        def current_retained_tokens() -> int:
            return sum(e.tokens for e in pre_entries if e.entry_id not in evicted_ids_set)

        # Step 2 (Pass 1): Trim unprotected tail entries oldest-first to satisfy effective_cap
        # (and free at least 1 token of summary headroom when target_tokens is enforced in summary mode).
        trimmed_unprotected = False
        for entry in pre_entries:
            if entry.entry_id in evicted_ids_set:
                continue
            is_protected = entry.is_pinned or entry.matches_any_anchor(normalized_anchors)
            if is_protected:
                continue
            ret_tokens = current_retained_tokens()
            need_tail_trim = ret_tokens > effective_cap or (
                target_tokens is not None
                and resolved_mode == CompactionMode.SUMMARY_BLOCK_REPLACEMENT
                and effective_cap >= 1
                and bool(evicted_ids_set)
                and ret_tokens == effective_cap
                and entry.tokens > 0
            )
            if need_tail_trim:
                evicted_ids_set.add(entry.entry_id)
                trimmed_unprotected = True

        if trimmed_unprotected:
            warnings.append("Trimmed unanchored tail entries to satisfy target token cap.")

        # Step 3 (Pass 2): If protected/pinned entries still exceed effective_cap, fold oldest
        # non-pinned protected entries first, then oldest pinned entries, reserving 1 summary token when effective_cap >= 1.
        folded_protected_ids: set[str] = set()
        if current_retained_tokens() > effective_cap:
            warnings.append(
                "Anchored/pinned entries exceeded target token budget; folded oldest anchored entries into bounded summary."
            )
            fold_ceiling = (effective_cap - 1) if effective_cap >= 1 else 0

            for entry in pre_entries:
                if current_retained_tokens() <= fold_ceiling:
                    break
                if entry.entry_id in evicted_ids_set or entry.is_pinned:
                    continue
                evicted_ids_set.add(entry.entry_id)
                folded_protected_ids.add(entry.entry_id)

            for entry in pre_entries:
                if current_retained_tokens() <= fold_ceiling:
                    break
                if entry.entry_id in evicted_ids_set or not entry.is_pinned:
                    continue
                evicted_ids_set.add(entry.entry_id)
                folded_protected_ids.add(entry.entry_id)

        evicted_entries = [e for e in pre_entries if e.entry_id in evicted_ids_set]
        retained_entries = [e for e in pre_entries if e.entry_id not in evicted_ids_set]
        folded_protected = [e for e in pre_entries if e.entry_id in folded_protected_ids]

        retained_tokens = sum(e.tokens for e in retained_entries)
        evicted_tokens = sum(e.tokens for e in evicted_entries)
        headroom = max(0, effective_cap - retained_tokens)
        max_summary_tokens = min(120, evicted_tokens, headroom)

        # Step 4: Synthesize at most ONE strictly bounded summary entry only after final partition is fixed.
        summary_entry: ContextEntry | None = None
        want_summary = (
            bool(evicted_entries)
            and (
                resolved_mode == CompactionMode.SUMMARY_BLOCK_REPLACEMENT
                or bool(folded_protected)
            )
            and max_summary_tokens >= 1
        )

        if want_summary:
            if summarizer is not None:
                raw_summary = summarizer.summarize(
                    evicted_entries,
                    reason=cleaned_reason,
                    keep_anchors=normalized_anchors,
                    max_summary_tokens=max_summary_tokens,
                )
            else:
                raw_summary = _fallback_structured_summary(
                    evicted_entries,
                    reason=cleaned_reason,
                    keep_anchors=normalized_anchors,
                    max_summary_tokens=max_summary_tokens,
                )

            fitted_summary = self._fit_text_to_estimator(raw_summary, max_summary_tokens)
            if fitted_summary is not None:
                actual_summary_tokens = self.estimate_tokens(fitted_summary)
                requested_set = set(normalized_anchors)
                summary_anchors: list[str] = [AnchorTag.SUMMARY.value]
                for folded_entry in folded_protected:
                    for anc in folded_entry.anchors:
                        if anc == AnchorTag.ACTIVE_EDIT.value:
                            continue
                        explicitly_kept = anc in requested_set or (
                            folded_entry.hypothesis_id is not None
                            and folded_entry.hypothesis_id in requested_set
                            and anc == AnchorTag.hypothesis_tag(folded_entry.hypothesis_id)
                        )
                        if explicitly_kept and anc not in summary_anchors:
                            summary_anchors.append(anc)

                prefix = "summary-cap" if folded_protected else "summary"
                summary_id = f"{prefix}-{self._compaction_seq:04d}"
                while self._ledger.contains(summary_id):
                    self._compaction_seq += 1
                    summary_id = f"{prefix}-{self._compaction_seq:04d}"

                summary_entry = ContextEntry(
                    entry_id=summary_id,
                    seq=self._ledger.allocate_seq(),
                    role="summary",
                    content=fitted_summary,
                    tokens=actual_summary_tokens,
                    phase=evicted_entries[-1].phase,
                    anchors=tuple(summary_anchors),
                    is_pinned=any(item.is_pinned for item in folded_protected),
                    is_summary=True,
                    archived_refs=tuple(e.entry_id for e in evicted_entries),
                    metadata={
                        "compaction_id": compaction_id,
                        "reason": cleaned_reason,
                        "compressed_count": len(evicted_entries),
                        "original_tokens": evicted_tokens,
                        "emergency_fold": bool(folded_protected),
                        "folded_count": len(folded_protected),
                        "ledger_tip_before": self._ledger.tip_digest,
                    },
                )
                self._ledger.append(summary_entry)

                first_evicted_seq = evicted_entries[0].seq
                new_active: list[ContextEntry] = []
                inserted = False
                for entry in retained_entries:
                    if not inserted and entry.seq > first_evicted_seq:
                        new_active.append(summary_entry)
                        inserted = True
                    new_active.append(entry)
                if not inserted:
                    new_active.append(summary_entry)
                retained_entries = new_active

        self._active_entries = retained_entries
        tokens_after = self.current_tokens
        tokens_reclaimed = max(0, tokens_before - tokens_after)

        evicted_ids = tuple(e.entry_id for e in evicted_entries)
        retained_ids = tuple(e.entry_id for e in self._active_entries)

        self._ledger.record_compaction_event(
            compaction_id=compaction_id,
            mode=resolved_mode,
            reason=cleaned_reason,
            keep_anchors=normalized_anchors,
            evicted_entry_ids=evicted_ids,
            retained_entry_ids=retained_ids,
            summary_entry_id=summary_entry.entry_id if summary_entry is not None else None,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
        )

        return WindowCompactionOutcome(
            compaction_id=compaction_id,
            mode=resolved_mode,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_reclaimed=tokens_reclaimed,
            evicted_entry_ids=evicted_ids,
            retained_entry_ids=retained_ids,
            summary_entry_id=summary_entry.entry_id if summary_entry is not None else None,
            unmatched_anchors=tuple(unmatched),
            ledger_tip_digest=self._ledger.tip_digest,
            warnings=tuple(warnings),
        )

    def _fit_text_to_estimator(self, text: str, max_tokens: int) -> str | None:
        """Deterministically bound summary text so self.estimate_tokens(result) <= max_tokens."""
        if max_tokens <= 0:
            return None
        cleaned = text.strip()
        if cleaned and self.estimate_tokens(cleaned) <= max_tokens:
            return cleaned

        words = cleaned.split()
        kept: list[str] = []
        for word in words:
            candidate = f"{' '.join(kept)} {word}" if kept else word
            if self.estimate_tokens(candidate) > max_tokens:
                break
            kept.append(word)
        if kept:
            joined = " ".join(kept)
            if self.estimate_tokens(joined) <= max_tokens:
                return joined

        for fallback in ("[SUMMARY]", "SUM OK", "DIGEST", "SUM", "S"):
            if self.estimate_tokens(fallback) <= max_tokens:
                return fallback

        # Final character-prefix search for arbitrary custom estimators.
        probe_source = cleaned or "SUM"
        upper = min(len(probe_source), max_tokens * 8)
        for length in range(upper, 0, -1):
            prefix = probe_source[:length].strip()
            if prefix and self.estimate_tokens(prefix) <= max_tokens:
                return prefix
        return None
