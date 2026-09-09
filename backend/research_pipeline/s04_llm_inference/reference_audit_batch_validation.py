"""Validate statement batch audit results before they are written.

The audit runner persists whole per-part reports, so every scheduled statement
in a batch must return exactly one result routed back to the expected source
part and statement index. This validation treats missing, duplicate, and
cross-part results as runner contract failures rather than model parse errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .run_llm_reference_audit import PartAuditState, StatementBatchJob


def validate_statement_batch_results(
    batch_job: StatementBatchJob,
    batch_results: Any,
    states: dict[Path, PartAuditState],
) -> list[tuple[Path, int, dict[str, Any]]]:
    """Return validated ``(part_path, statement_index, result)`` audit rows."""
    if not isinstance(batch_results, list):
        raise TypeError(
            f"Statement batch job for {batch_job.source_part_path} returned "
            f"{type(batch_results).__name__}, expected list[dict] "
            f"(batch_size={batch_job.batch_size})"
        )

    expected_pairs = {
        (statement_job.source_part_path, statement_job.statement_index)
        for statement_job in batch_job.statement_jobs
    }
    seen_pairs: set[tuple[Path, int]] = set()
    validated: list[tuple[Path, int, dict[str, Any]]] = []
    for statement_result in batch_results:
        if not isinstance(statement_result, dict):
            raise TypeError(
                f"Statement batch job for {batch_job.source_part_path} returned "
                f"{type(statement_result).__name__} item, expected dict"
            )
        if "source_part_path" not in statement_result:
            raise KeyError(
                "Statement batch result missing source_part_path for scheduled "
                f"batch {batch_job.source_part_path}"
            )
        if "statement_index" not in statement_result:
            raise KeyError(
                "Statement batch result missing statement_index for scheduled "
                f"batch {batch_job.source_part_path}"
            )

        try:
            part_path = Path(statement_result["source_part_path"])
        except TypeError as exc:
            raise TypeError(
                "Statement batch result source_part_path must be path-like for "
                f"scheduled batch {batch_job.source_part_path}"
            ) from exc
        statement_index = statement_result["statement_index"]
        if not isinstance(statement_index, int) or isinstance(statement_index, bool):
            raise TypeError(
                "Statement batch result statement_index must be a non-bool int "
                "for scheduled "
                f"batch {batch_job.source_part_path}"
            )
        if part_path not in states:
            raise RuntimeError(
                "Statement batch result routed to unknown source part "
                f"{part_path}; scheduled batch source was {batch_job.source_part_path}"
            )
        result_pair = (part_path, statement_index)
        if result_pair not in expected_pairs:
            raise RuntimeError(
                "Statement batch result was not scheduled for this batch: "
                f"{part_path}#{statement_index}; scheduled batch source was "
                f"{batch_job.source_part_path}"
            )
        if result_pair in seen_pairs:
            raise RuntimeError(
                "Statement batch result duplicated scheduled statement: "
                f"{part_path}#{statement_index}; scheduled batch source was "
                f"{batch_job.source_part_path}"
            )
        seen_pairs.add(result_pair)
        validated.append((part_path, statement_index, statement_result))

    missing_pairs = expected_pairs - seen_pairs
    if missing_pairs:
        formatted_missing = ", ".join(
            f"{part_path}#{statement_index}"
            for part_path, statement_index in sorted(
                missing_pairs, key=lambda pair: (str(pair[0]), pair[1])
            )
        )
        raise RuntimeError(
            "Statement batch result missing scheduled statements for "
            f"{batch_job.source_part_path}: {formatted_missing}"
        )
    return validated
