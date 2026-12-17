"""Practical offline use cases exercising autonomous-context-compactor."""

from __future__ import annotations

import copy
from typing import Any

from autonomous_compactor.ledger import CompactionMode
from use_cases._common import validate_budget_window, validate_mode, validate_seed
from use_cases.compliance_audit_pipeline import (
    SLUG as COMPLIANCE_AUDIT_SLUG,
    SUMMARY as COMPLIANCE_AUDIT_SUMMARY,
    TITLE as COMPLIANCE_AUDIT_TITLE,
    build_audit_workload,
    run_audit_strategy_only,
    run_compliance_audit_pipeline,
)
from use_cases.incident_warroom_triage import (
    SLUG as INCIDENT_TRIAGE_SLUG,
    SUMMARY as INCIDENT_TRIAGE_SUMMARY,
    TITLE as INCIDENT_TRIAGE_TITLE,
    build_incident_scenario,
    run_incident_triage,
    run_incident_triage_policy_only,
)
from use_cases.schema_migration_rollback import (
    SLUG as SCHEMA_MIGRATION_SLUG,
    SUMMARY as SCHEMA_MIGRATION_SUMMARY,
    TITLE as SCHEMA_MIGRATION_TITLE,
    build_migration_scenario,
    run_migration_policy_only,
    run_schema_migration_rollback,
)

USE_CASE_SPECS: tuple[dict[str, str], ...] = (
    {
        "slug": INCIDENT_TRIAGE_SLUG,
        "title": INCIDENT_TRIAGE_TITLE,
        "summary": INCIDENT_TRIAGE_SUMMARY,
        "module": f"use_cases/{INCIDENT_TRIAGE_SLUG}.py",
    },
    {
        "slug": SCHEMA_MIGRATION_SLUG,
        "title": SCHEMA_MIGRATION_TITLE,
        "summary": SCHEMA_MIGRATION_SUMMARY,
        "module": f"use_cases/{SCHEMA_MIGRATION_SLUG}.py",
    },
    {
        "slug": COMPLIANCE_AUDIT_SLUG,
        "title": COMPLIANCE_AUDIT_TITLE,
        "summary": COMPLIANCE_AUDIT_SUMMARY,
        "module": f"use_cases/{COMPLIANCE_AUDIT_SLUG}.py",
    },
)


def list_use_cases() -> list[dict[str, str]]:
    """Return detached copies of all registered practical use-case descriptors."""
    return copy.deepcopy(list(USE_CASE_SPECS))


def run_use_case(
    slug: str,
    *,
    seed: int = 42,
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
) -> dict[str, Any]:
    """Run a single practical use case by slug and return its detached result dict.

    Note: ``mode`` selects the guarded compaction strategy for ``incident_warroom_triage``
    and ``schema_migration_rollback``; ``compliance_audit_pipeline`` always compares both
    guarded modes (``summary_block_replacement`` and ``sliding_window_anchors``) alongside
    ``fixed_threshold`` on the identical workload.
    """
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError("slug must be a non-empty string")
    cleaned_slug = slug.strip()
    validate_seed(seed)
    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    resolved_mode = validate_mode(mode)

    if cleaned_slug == INCIDENT_TRIAGE_SLUG:
        return run_incident_triage(
            seed=seed,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=resolved_mode,
        )
    if cleaned_slug == SCHEMA_MIGRATION_SLUG:
        return run_schema_migration_rollback(
            seed=seed,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=resolved_mode,
        )
    if cleaned_slug == COMPLIANCE_AUDIT_SLUG:
        return run_compliance_audit_pipeline(
            seed=seed,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
        )

    valid = ", ".join(spec["slug"] for spec in USE_CASE_SPECS)
    raise ValueError(f"Unknown use-case slug '{slug}'. Expected one of: {valid}")


def run_all_use_cases(
    *,
    seed: int = 42,
    max_tokens: int = 1200,
    hard_cap_ratio: float = 0.85,
    mode: CompactionMode | str = CompactionMode.SUMMARY_BLOCK_REPLACEMENT,
) -> dict[str, Any]:
    """Execute all registered practical use cases and return a detached summary bundle."""
    validate_seed(seed)
    validated_max, validated_ratio = validate_budget_window(max_tokens, hard_cap_ratio)
    resolved_mode = validate_mode(mode)

    results = [
        run_use_case(
            spec["slug"],
            seed=seed,
            max_tokens=validated_max,
            hard_cap_ratio=validated_ratio,
            mode=resolved_mode,
        )
        for spec in USE_CASE_SPECS
    ]
    return copy.deepcopy({"use_cases": results})


__all__ = [
    "COMPLIANCE_AUDIT_SLUG",
    "INCIDENT_TRIAGE_SLUG",
    "SCHEMA_MIGRATION_SLUG",
    "USE_CASE_SPECS",
    "build_audit_workload",
    "build_incident_scenario",
    "build_migration_scenario",
    "list_use_cases",
    "run_all_use_cases",
    "run_audit_strategy_only",
    "run_compliance_audit_pipeline",
    "run_incident_triage",
    "run_incident_triage_policy_only",
    "run_migration_policy_only",
    "run_schema_migration_rollback",
    "run_use_case",
]
