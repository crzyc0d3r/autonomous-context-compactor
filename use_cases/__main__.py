"""CLI entrypoint for running practical autonomous-context-compactor use cases."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Any, Sequence, TextIO

from autonomous_compactor.ledger import CompactionMode
from use_cases import USE_CASE_SPECS, run_all_use_cases, run_use_case


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for python -m use_cases."""
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run deterministic offline practical use cases for autonomous-context-compactor.",
    )
    parser.add_argument(
        "--use-case",
        type=str,
        default=None,
        choices=[spec["slug"] for spec in USE_CASE_SPECS],
        help="Run a single use case by slug (default: run all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic scenario seed (default: 42).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1200,
        help="Active working window token budget (default: 1200).",
    )
    parser.add_argument(
        "--hard-cap",
        type=float,
        default=0.85,
        help="Emergency safety-net fallback ratio in (0, 1] (default: 0.85).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=CompactionMode.SUMMARY_BLOCK_REPLACEMENT.value,
        choices=[m.value for m in CompactionMode],
        help=(
            "Compaction mode for incident_warroom_triage and schema_migration_rollback "
            "(compliance_audit_pipeline always compares both guarded modes side-by-side)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured deterministic JSON output.",
    )
    return parser


def _format_text(payload: dict[str, Any]) -> str:
    lines = ["=== Autonomous Context Compactor: Practical Use Cases ==="]
    for item in payload["use_cases"]:
        metrics = item["metrics"]
        lines.append("")
        lines.append(f"[{item['slug']}] {item['title']}")
        lines.append(f"  Summary: {item['summary']}")
        for key in sorted(metrics):
            val = metrics[key]
            if isinstance(val, float):
                lines.append(f"  - {key}: {val:.4f}")
            else:
                lines.append(f"  - {key}: {val}")
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run practical use cases and print ASCII text or JSON."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    raw_args = list(sys.argv[1:] if argv is None else argv)

    parser = build_parser()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            args = parser.parse_args(raw_args)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1

    try:
        if args.use_case is not None:
            single = run_use_case(
                args.use_case,
                seed=args.seed,
                max_tokens=args.max_tokens,
                hard_cap_ratio=args.hard_cap,
                mode=args.mode,
            )
            payload: dict[str, Any] = {"use_cases": [single]}
        else:
            payload = run_all_use_cases(
                seed=args.seed,
                max_tokens=args.max_tokens,
                hard_cap_ratio=args.hard_cap,
                mode=args.mode,
            )

        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True), file=out)
        else:
            print(_format_text(payload), file=out)
        return 0
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"Error: {exc}", file=err)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
