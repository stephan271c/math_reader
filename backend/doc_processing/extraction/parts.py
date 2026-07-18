"""Flatten chunk-level extraction parts into document-order statements.

Flattening is where pipeline-local statement identity is assigned. The original
part name and part-local index are retained so span enrichment can resolve text
inside the source chunk before translating to document offsets.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    FlattenedStatementPayload,
    NormalizedExtractionPayload,
)


class ExtractionPartPayloadError(ValueError):
    """Raised when a raw extraction part fails its admission contract."""


@dataclass(frozen=True, slots=True)
class FlattenedStatements:
    """Canonical extraction parts with assigned document-order statements."""

    statements: list[FlattenedStatementPayload]
    processed: int
    skipped: int
    source_files: list[str]
    valid_part_names: list[str]


def attach_part_metadata(
    statement: ExtractedStatementPayload,
    *,
    global_index: int,
    part_file: str,
    part_statement_index: int,
) -> FlattenedStatementPayload:
    """Attach document-order identity while preserving the chunk-local origin."""

    entry: dict[str, Any] = dict(statement)
    entry["index"] = global_index
    entry["part_file"] = part_file
    entry["part_statement_index"] = part_statement_index
    return cast(FlattenedStatementPayload, entry)


def flatten_statement_payloads_strict(
    payloads: Iterable[tuple[str, NormalizedExtractionPayload]],
) -> FlattenedStatements:
    """Mechanically flatten already normalized extraction parts without reparsing."""

    statements: list[FlattenedStatementPayload] = []
    processed = 0
    source_files: list[str] = []
    valid_part_names: list[str] = []

    for part_name, payload in payloads:
        source_file = payload["source_file"]
        if source_file:
            source_files.append(source_file)

        processed += 1
        valid_part_names.append(part_name)
        for local_idx, item in enumerate(payload["response"]):
            statements.append(
                attach_part_metadata(
                    item,
                    global_index=len(statements),
                    part_file=part_name,
                    part_statement_index=local_idx,
                )
            )

    return FlattenedStatements(
        statements=statements,
        processed=processed,
        skipped=0,
        source_files=source_files,
        valid_part_names=valid_part_names,
    )


__all__ = [
    "ExtractionPartPayloadError",
    "FlattenedStatements",
    "attach_part_metadata",
    "flatten_statement_payloads_strict",
]
