"""Deterministic offline summarizer and optional stdlib HTTP LLM compaction adapter."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

from autonomous_compactor.ledger import (
    AnchorTag,
    CompactionMode,
    ContextEntry,
    estimate_tokens,
    normalize_anchor_sequence,
    validate_non_empty_str,
    validate_positive_int,
)

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"


@dataclass(frozen=True)
class CompactionDecision:
    """Structured tool-call recommendation produced by an adapter or heuristic policy."""

    should_compact: bool
    reason: str
    keep_anchors: tuple[str, ...]
    mode: CompactionMode
    source: str

    def to_tool_call(self) -> dict[str, Any] | None:
        """Convert decision into an agent tool-call payload if should_compact is True."""
        if not self.should_compact:
            return None
        return {
            "name": "compact_context",
            "arguments": {
                "reason": self.reason,
                "keep_anchors": list(self.keep_anchors),
                "mode": self.mode.value,
            },
        }


class DeterministicSummarizer:
    """Reproducible offline compaction summarizer and phase-transition decision heuristic."""

    def summarize(
        self,
        entries: Sequence[ContextEntry],
        *,
        reason: str,
        keep_anchors: Sequence[str] = (),
        max_summary_tokens: int = 120,
    ) -> str:
        """Synthesize a deterministic structured [COMPACTION SUMMARY] block."""
        cleaned_reason = validate_non_empty_str(reason, "reason")
        normalized_anchors = normalize_anchor_sequence(keep_anchors, field_name="keep_anchors")
        budget = validate_positive_int(max_summary_tokens, "max_summary_tokens")

        if not entries:
            return self._fit_to_budget(
                f"[COMPACTION SUMMARY] reason={cleaned_reason} | compressed_entries=0",
                budget,
            )

        phases: list[str] = []
        hypotheses: list[str] = []
        decisions: list[str] = []
        subtask_notes: list[str] = []
        entry_ids = [entry.entry_id for entry in entries]
        original_tokens = sum(entry.tokens for entry in entries)

        for entry in entries:
            if entry.phase not in phases:
                phases.append(entry.phase)
            if entry.hypothesis_id and entry.hypothesis_id not in hypotheses:
                hypotheses.append(entry.hypothesis_id)
            for anc in entry.anchors:
                if anc.startswith("hypothesis:"):
                    hid = anc.split(":", 1)[1]
                    if hid and hid not in hypotheses:
                        hypotheses.append(hid)

            compact_line = " ".join(entry.content.strip().split())
            if len(compact_line) > 76:
                compact_line = compact_line[:73] + "..."

            if AnchorTag.DECISION.value in entry.anchors or AnchorTag.VERIFICATION.value in entry.anchors:
                decisions.append(f"{entry.phase}:{entry.entry_id}: {compact_line}")
            elif entry.hypothesis_id is not None or AnchorTag.HYPOTHESIS.value in entry.anchors:
                decisions.append(f"hyp({entry.hypothesis_id or 'tagged'}): {compact_line}")
            elif entry.role in ("assistant", "summary"):
                subtask_notes.append(f"{entry.entry_id}({entry.phase}): {compact_line}")

        if not decisions and not subtask_notes:
            first_text = " ".join(entries[0].content.strip().split())[:64]
            subtask_notes.append(f"{entries[0].entry_id}: {first_text}")

        first_digest = entries[0].compute_content_digest()[:12]
        last_digest = entries[-1].compute_content_digest()[:12]
        ref_preview = ",".join(entry_ids[:8]) + ("..." if len(entry_ids) > 8 else "")

        lines = [
            f"[COMPACTION SUMMARY] reason={cleaned_reason}",
            (
                f"span={entries[0].entry_id}..{entries[-1].entry_id} "
                f"(count={len(entries)}, tokens={original_tokens}, digests={first_digest}..{last_digest})"
            ),
            f"phases={','.join(phases)} | refs={ref_preview}",
        ]
        if hypotheses:
            lines.append(f"hypotheses={','.join(hypotheses)}")
        if normalized_anchors:
            lines.append(f"anchors={','.join(normalized_anchors)}")

        for item in decisions[:3]:
            candidate = "\n".join(lines + [f"preserved: {item}"])
            if estimate_tokens(candidate) <= budget:
                lines.append(f"preserved: {item}")

        for note in subtask_notes[:3]:
            candidate = "\n".join(lines + [f"outcome: {note}"])
            if estimate_tokens(candidate) <= budget:
                lines.append(f"outcome: {note}")

        return self._fit_to_budget("\n".join(lines), budget)

    def decide_compaction(
        self,
        entries: Sequence[ContextEntry],
        *,
        phase_transition: bool,
        has_open_transactions: bool,
        utilization: float,
        keep_anchors: Sequence[str] = ("system", "goal", "decision"),
        min_transition_utilization: float = 0.25,
        default_mode: CompactionMode = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
    ) -> CompactionDecision:
        """Deterministically decide whether the agent should invoke compact_context."""
        normalized_anchors = normalize_anchor_sequence(keep_anchors, field_name="keep_anchors")
        resolved_mode = CompactionMode.from_value(default_mode)

        if has_open_transactions:
            return CompactionDecision(
                should_compact=False,
                reason="Open edit transactions or unverified files present; deferring compaction.",
                keep_anchors=normalized_anchors,
                mode=resolved_mode,
                source="deterministic_heuristic",
            )

        if phase_transition and utilization >= min_transition_utilization and len(entries) > 3:
            latest_phase = entries[-1].phase if entries else "completed_phase"
            return CompactionDecision(
                should_compact=True,
                reason=f"Completed phase '{latest_phase}' cleanly with verified state.",
                keep_anchors=normalized_anchors,
                mode=resolved_mode,
                source="deterministic_heuristic",
            )

        return CompactionDecision(
            should_compact=False,
            reason="Below opportunistic compaction trigger or not at a phase boundary.",
            keep_anchors=normalized_anchors,
            mode=resolved_mode,
            source="deterministic_heuristic",
        )

    @staticmethod
    def _fit_to_budget(text: str, max_tokens: int) -> str:
        if estimate_tokens(text) <= max_tokens:
            return text
        if max_tokens <= 1:
            return "SUM"
        if max_tokens == 2:
            return "SUM OK"
        words = text.split()
        kept: list[str] = []
        for word in words:
            candidate = " ".join(kept + [word]) if kept else word
            if estimate_tokens(candidate) > max_tokens:
                break
            kept.append(word)
        if not kept:
            return "SUM OK" if max_tokens >= 2 else "SUM"
        result = " ".join(kept)
        if not result.startswith("[COMPACTION") and estimate_tokens("[SUMMARY] " + result) <= max_tokens:
            result = "[SUMMARY] " + result
        return result


class LLMCompactionAdapter:
    """Optional live OPENAI_API_KEY / ANTHROPIC_API_KEY adapter with deterministic offline fallback."""

    def __init__(
        self,
        *,
        provider: str = "auto",
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
        openai_model: str = DEFAULT_OPENAI_MODEL,
        anthropic_model: str = DEFAULT_ANTHROPIC_MODEL,
        timeout_seconds: float = 10.0,
        offline_only: bool = False,
        env: Mapping[str, str] | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
        fallback_summarizer: DeterministicSummarizer | None = None,
    ) -> None:
        cleaned_provider = validate_non_empty_str(provider, "provider").lower()
        if cleaned_provider not in ("auto", "openai", "anthropic", "offline"):
            raise ValueError(
                f"Unsupported provider '{provider}'. Expected 'auto', 'openai', 'anthropic', or 'offline'."
            )
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive number")

        env_source = env if env is not None else os.environ
        resolved_openai_key = (
            openai_api_key if openai_api_key is not None else env_source.get("OPENAI_API_KEY", "")
        ).strip()
        resolved_anthropic_key = (
            anthropic_api_key
            if anthropic_api_key is not None
            else env_source.get("ANTHROPIC_API_KEY", "")
        ).strip()

        self._provider_preference = cleaned_provider
        self._openai_api_key = resolved_openai_key
        self._anthropic_api_key = resolved_anthropic_key
        self._openai_model = validate_non_empty_str(openai_model, "openai_model")
        self._anthropic_model = validate_non_empty_str(anthropic_model, "anthropic_model")
        self._timeout_seconds = float(timeout_seconds)
        self._offline_only = bool(offline_only)
        self._urlopen = urlopen_fn if urlopen_fn is not None else urllib.request.urlopen
        self._fallback = (
            fallback_summarizer if fallback_summarizer is not None else DeterministicSummarizer()
        )
        self._live_calls: int = 0
        self._fallback_count: int = 0
        self._last_error: str | None = None

    @property
    def active_provider(self) -> str:
        """Return resolved provider ('openai', 'anthropic', or 'offline')."""
        if self._offline_only or self._provider_preference == "offline":
            return "offline"
        if self._provider_preference == "openai":
            return "openai" if self._openai_api_key else "offline"
        if self._provider_preference == "anthropic":
            return "anthropic" if self._anthropic_api_key else "offline"
        # 'auto' resolution order: OpenAI then Anthropic then offline deterministic fallback.
        if self._openai_api_key:
            return "openai"
        if self._anthropic_api_key:
            return "anthropic"
        return "offline"

    @property
    def is_live_configured(self) -> bool:
        """True only when a live HTTP provider key is non-empty and offline_only is False."""
        return self.active_provider in ("openai", "anthropic")

    @property
    def live_calls(self) -> int:
        """Number of successful live HTTP LLM calls completed."""
        return self._live_calls

    @property
    def fallback_count(self) -> int:
        """Number of times live HTTP failed and fell back to deterministic summarization."""
        return self._fallback_count

    @property
    def last_error(self) -> str | None:
        """Most recent network or response parsing error encountered during live mode."""
        return self._last_error

    def summarize(
        self,
        entries: Sequence[ContextEntry],
        *,
        reason: str,
        keep_anchors: Sequence[str] = (),
        max_summary_tokens: int = 120,
    ) -> str:
        """Summarize compressed entries via live provider if configured, else offline fallback."""
        cleaned_reason = validate_non_empty_str(reason, "reason")
        normalized_anchors = normalize_anchor_sequence(keep_anchors, field_name="keep_anchors")
        budget = validate_positive_int(max_summary_tokens, "max_summary_tokens")

        provider = self.active_provider
        if provider == "offline" or not entries:
            return self._fallback.summarize(
                entries,
                reason=cleaned_reason,
                keep_anchors=normalized_anchors,
                max_summary_tokens=budget,
            )

        prompt = self._build_summary_prompt(
            entries,
            reason=cleaned_reason,
            keep_anchors=normalized_anchors,
            max_summary_tokens=budget,
        )
        try:
            if provider == "openai":
                raw_text = self._call_openai(prompt, max_tokens=budget)
            else:
                raw_text = self._call_anthropic(prompt, max_tokens=budget)
            cleaned_text = raw_text.strip()
            if not cleaned_text:
                raise ValueError("Empty summary text returned by live provider")
            if not cleaned_text.startswith("[COMPACTION SUMMARY]"):
                cleaned_text = f"[COMPACTION SUMMARY] reason={cleaned_reason}\n{cleaned_text}"
            self._live_calls += 1
            return DeterministicSummarizer._fit_to_budget(cleaned_text, budget)
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            self._fallback_count += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            return self._fallback.summarize(
                entries,
                reason=cleaned_reason,
                keep_anchors=normalized_anchors,
                max_summary_tokens=budget,
            )

    def decide_compaction(
        self,
        entries: Sequence[ContextEntry],
        *,
        phase_transition: bool,
        has_open_transactions: bool,
        utilization: float,
        keep_anchors: Sequence[str] = ("system", "goal", "decision"),
        default_mode: CompactionMode = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
    ) -> CompactionDecision:
        """Recommend whether to invoke compact_context using live JSON or deterministic policy."""
        normalized_anchors = normalize_anchor_sequence(keep_anchors, field_name="keep_anchors")
        resolved_mode = CompactionMode.from_value(default_mode)

        if has_open_transactions or self.active_provider == "offline":
            return self._fallback.decide_compaction(
                entries,
                phase_transition=phase_transition,
                has_open_transactions=has_open_transactions,
                utilization=utilization,
                keep_anchors=normalized_anchors,
                default_mode=resolved_mode,
            )

        prompt = (
            "Respond ONLY with a JSON object {\"should_compact\": bool, \"reason\": str, "
            "\"keep_anchors\": [str], \"mode\": \"summary_block_replacement\"|\"sliding_window_anchors\"}.\n"
            f"State: entry_count={len(entries)}, phase_transition={phase_transition}, "
            f"utilization={utilization:.3f}, candidate_anchors={list(normalized_anchors)}."
        )
        try:
            if self.active_provider == "openai":
                raw = self._call_openai(prompt, max_tokens=120)
            else:
                raw = self._call_anthropic(prompt, max_tokens=120)
            parsed = json.loads(raw.strip())
            if not isinstance(parsed, Mapping):
                raise ValueError("Decision response must be a JSON object")
            should_compact = bool(parsed.get("should_compact", False))
            reason = validate_non_empty_str(
                str(parsed.get("reason", "Model-triggered compaction check")), "reason"
            )
            anchors = normalize_anchor_sequence(
                parsed.get("keep_anchors", normalized_anchors), field_name="keep_anchors"
            )
            mode = CompactionMode.from_value(parsed.get("mode", resolved_mode.value))
            self._live_calls += 1
            return CompactionDecision(
                should_compact=should_compact,
                reason=reason,
                keep_anchors=anchors,
                mode=mode,
                source=f"live_{self.active_provider}",
            )
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            self._fallback_count += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            return self._fallback.decide_compaction(
                entries,
                phase_transition=phase_transition,
                has_open_transactions=has_open_transactions,
                utilization=utilization,
                keep_anchors=normalized_anchors,
                default_mode=resolved_mode,
            )

    @staticmethod
    def _build_summary_prompt(
        entries: Sequence[ContextEntry],
        *,
        reason: str,
        keep_anchors: Sequence[str],
        max_summary_tokens: int,
    ) -> str:
        rendered = "\n".join(
            f"- [{e.entry_id}][phase={e.phase}][role={e.role}][anchors={','.join(e.anchors)}] {e.content[:240]}"
            for e in entries
        )
        return (
            f"Create a concise [COMPACTION SUMMARY] under {max_summary_tokens} tokens.\n"
            f"Reason: {reason}\n"
            f"Preserve anchors and hypotheses matching: { ','.join(keep_anchors) }\n"
            f"Entries to compress:\n{rendered}"
        )

    def _call_openai(self, prompt: str, *, max_tokens: int) -> str:
        payload = json.dumps(
            {
                "model": self._openai_model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": [
                    {
                        "role": "system",
                        "content": "You synthesize deterministic context compaction blocks for coding agents.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            OPENAI_API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._openai_api_key}",
            },
            method="POST",
        )
        with self._urlopen(request, timeout=self._timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        choices = body["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI response missing choices")
        content = choices[0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("OpenAI message content is not a string")
        return content

    def _call_anthropic(self, prompt: str, *, max_tokens: int) -> str:
        payload = json.dumps(
            {
                "model": self._anthropic_model,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            ANTHROPIC_API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with self._urlopen(request, timeout=self._timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        blocks = body["content"]
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("Anthropic response missing content blocks")
        text = blocks[0]["text"]
        if not isinstance(text, str):
            raise ValueError("Anthropic content text is not a string")
        return text
