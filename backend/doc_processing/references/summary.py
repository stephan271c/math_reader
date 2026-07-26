"""Build the stable summary payload emitted by directory resolution."""

from __future__ import annotations

from typing import Any

from .stats import ResolutionStats


def build_reference_resolution_summary(
    *,
    stats: ResolutionStats,
    statements_total: int,
    bbox_index_loaded: bool,
    extra_fields: dict[str, Any],
) -> dict[str, Any]:
    """Combine raw counters with caller-provided run metadata."""
    summary = dict(extra_fields)
    summary["statements_total"] = statements_total
    summary.update(stats.summary_snapshot())
    summary["bbox_index_loaded"] = bbox_index_loaded
    return summary
