"""Shared deterministic contracts for offline review sweeps."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Iterable
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any


def simplex_triplets(
    *, step: float, min_weight: float
) -> list[tuple[float, float, float]]:
    """Return a discrete three-weight simplex after validating its grid."""

    if not math.isfinite(step) or step <= 0:
        raise ValueError("Weight step must be positive.")
    if not math.isfinite(min_weight) or min_weight < 0:
        raise ValueError("Minimum weight must be non-negative.")
    step_decimal = Decimal(str(step))
    units_decimal = Decimal(1) / step_decimal
    if units_decimal != units_decimal.to_integral_value():
        raise ValueError("Weight step must divide 1.0 exactly.")
    units = int(units_decimal)
    min_units = int(
        (Decimal(str(min_weight)) / step_decimal).to_integral_value(
            rounding=ROUND_CEILING
        )
    )
    return [
        (
            round(first * step, 10),
            round(second * step, 10),
            round((units - first - second) * step, 10),
        )
        for first in range(min_units, units + 1)
        for second in range(min_units, units + 1 - first)
        if units - first - second >= min_units
    ]


def validate_grid_budget(
    profile_count: int,
    *,
    allow_large_grid: bool,
    max_profiles_without_allow: int,
    default_threshold_mode: str,
    grid_name: str,
) -> None:
    """Protect offline sweeps from accidentally launching an oversized grid."""

    if profile_count < 0:
        raise ValueError("Profile count must be non-negative.")
    if allow_large_grid or profile_count <= max_profiles_without_allow:
        return
    raise ValueError(
        f"Refusing to evaluate {profile_count} profiles without --allow-large-grid. "
        f"Use --threshold-mode {default_threshold_mode} for the intended "
        f"weight-only sweep, or pass --allow-large-grid for {grid_name}."
    )


def append_missing_review_labels(
    path: Path,
    *,
    fieldnames: list[str],
    review_rows: Iterable[dict[str, Any]],
    make_stub: Callable[[dict[str, Any]], dict[str, Any]],
    case_id_for_row: Callable[[dict[str, Any]], object] = lambda row: row.get(
        "case_id"
    ),
) -> None:
    """Append one stub per new case while preserving all human-edited rows."""

    path.parent.mkdir(parents=True, exist_ok=True)
    existing_case_ids: set[str] = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            existing_case_ids = {
                str(row.get("case_id") or "").strip()
                for row in csv.DictReader(handle)
                if str(row.get("case_id") or "").strip()
            }

    unique_cases: dict[str, dict[str, Any]] = {}
    for row in review_rows:
        case_id = str(case_id_for_row(row) or "").strip()
        if case_id:
            unique_cases.setdefault(case_id, row)
    missing = [
        row
        for case_id, row in sorted(unique_cases.items())
        if case_id not in existing_case_ids
    ]

    mode = "a" if path.exists() else "w"
    with path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        writer.writerows(make_stub(row) for row in missing)


def merge_review_label_rows(
    *,
    review_rows: Iterable[dict[str, Any]],
    seed_rows: dict[str, dict[str, Any]],
    existing_rows: dict[str, dict[str, Any]],
    make_stub: Callable[[dict[str, Any]], dict[str, Any]],
    sort_key: Callable[[dict[str, Any]], tuple[Any, ...]],
) -> list[dict[str, Any]]:
    """Merge generated cases without overwriting seeded or existing labels."""

    labels = dict(seed_rows)
    labels.update(existing_rows)
    for review_row in review_rows:
        case_id = str(review_row.get("case_id") or "").strip()
        if case_id and case_id not in labels:
            labels[case_id] = make_stub(review_row)
    return sorted(labels.values(), key=sort_key)
