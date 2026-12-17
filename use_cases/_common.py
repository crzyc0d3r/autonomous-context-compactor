"""Shared strict validation, deep-copy, and telemetry helpers for practical use cases."""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Iterable, Mapping

from autonomous_compactor.ledger import (
    AnchorTag,
    CompactionMode,
    validate_anchor_tag,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_positive_int,
    validate_ratio,
)


def validate_seed(seed: Any, name: str = "seed") -> int:
    """Validate that seed is an integer and not a boolean."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"{name} must be an integer, got {type(seed).__name__}")
    return seed


def validate_bool(value: Any, name: str) -> bool:
    """Validate that value is strictly a boolean."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def validate_budget_window(
    max_tokens: Any,
    hard_cap_ratio: Any,
    *,
    min_max_tokens: int = 200,
    min_hard_cap_tokens: int = 120,
) -> tuple[int, float]:
    """Validate working-window token budget and safety-net hard-cap ratio."""
    validated_max = validate_positive_int(max_tokens, "max_tokens")
    if validated_max < min_max_tokens:
        raise ValueError(
            f"max_tokens must be >= {min_max_tokens} for multi-phase compaction workflows, "
            f"got {validated_max}"
        )
    validated_ratio = validate_ratio(hard_cap_ratio, "hard_cap_ratio")
    hard_cap_tokens = max(1, int(math.ceil(round(validated_ratio * validated_max, 9))))
    if hard_cap_tokens < min_hard_cap_tokens:
        raise ValueError(
            f"hard_cap_ratio ({validated_ratio}) with max_tokens ({validated_max}) yields "
            f"hard_cap_tokens={hard_cap_tokens}, which must be >= {min_hard_cap_tokens}"
        )
    return validated_max, validated_ratio


def validate_mode(mode: CompactionMode | str) -> CompactionMode:
    """Validate and normalize a CompactionMode argument."""
    return CompactionMode.from_value(mode)


def validate_json_serializable(value: Any, name: str = "metadata") -> Any:
    """Return a deep copy of value after confirming it is strictly JSON-serializable."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    try:
        copied = copy.deepcopy(dict(value))
        json.dumps(copied, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be strictly JSON-serializable without NaN/Inf: {exc}") from exc
    return copied


def materialize_non_empty_items(
    items: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int | None = None,
) -> list[Any]:
    """Materialize an iterable once (including generators) while rejecting bare strings/mappings."""
    if isinstance(items, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{name} must be a sequence or iterable of items, not {type(items).__name__}")
    if not isinstance(items, Iterable):
        raise ValueError(f"{name} must be an iterable, got {type(items).__name__}")
    if isinstance(items, (set, frozenset)):
        # Sort sets deterministically only when elements are strings; reject mixed/unorderable sets.
        raw_list = list(items)
        if not all(isinstance(elem, str) for elem in raw_list):
            raise ValueError(f"{name} cannot be a set containing non-string elements")
        materialized = sorted(raw_list)
    else:
        materialized = list(items)

    if len(materialized) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} item(s), got {len(materialized)}")
    if max_len is not None and len(materialized) > max_len:
        raise ValueError(f"{name} must contain at most {max_len} item(s), got {len(materialized)}")
    return materialized


def validate_unique_str_list(
    items: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int | None = None,
    as_anchor_tags: bool = False,
) -> tuple[str, ...]:
    """Validate a non-empty iterable of unique non-empty strings (or anchor tags)."""
    materialized = materialize_non_empty_items(items, name, min_len=min_len, max_len=max_len)
    seen: set[str] = set()
    cleaned: list[str] = []
    for idx, item in enumerate(materialized):
        if as_anchor_tags:
            val = validate_anchor_tag(item)
        else:
            val = validate_non_empty_str(item, f"{name}[{idx}]")
        if val in seen:
            raise ValueError(f"Duplicate value '{val}' in {name}")
        seen.add(val)
        cleaned.append(val)
    return tuple(cleaned)


def validate_token_count(value: Any, name: str, *, max_tokens: int) -> int:
    """Validate an entry token count in [1, max_tokens]."""
    count = validate_positive_int(value, name)
    if count > max_tokens:
        raise ValueError(f"{name} ({count}) cannot exceed max_tokens ({max_tokens})")
    return count


def validate_hypothesis_id(value: Any, name: str = "hypothesis_id") -> str:
    """Validate a hypothesis ID including the combined 'hypothesis:<id>' <= 128-char anchor bound."""
    cleaned = validate_anchor_tag(value)
    prefixed = AnchorTag.hypothesis_tag(cleaned)
    try:
        validate_anchor_tag(prefixed)
    except ValueError as exc:
        raise ValueError(
            f"{name} '{cleaned}' exceeds maximum length when prefixed as '{prefixed}' (max 117 chars)"
        ) from exc
    return cleaned


def validate_optional_anchor_id(value: Any, name: str) -> str | None:
    """Validate an optional anchor/hypothesis identifier."""
    if value is None:
        return None
    return validate_anchor_tag(value)


def validate_non_negative_count(value: Any, name: str) -> int:
    """Validate a non-negative integer count."""
    return validate_non_negative_int(value, name)


def clone_result(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a deep defensive copy of a structured output payload."""
    return copy.deepcopy(payload)
