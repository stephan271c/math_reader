from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    FlattenedStatementPayload,
)
from doc_processing.extraction.normalization import as_extracted_statement_payload

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FlattenedStatements:
    statements: list[FlattenedStatementPayload]
    processed: int
    skipped: int
    source_files: list[str]
    valid_part_names: list[str]


def attach_part_metadata(
    statement: ExtractedStatementPayload | Mapping[str, Any],
    *,
    global_index: int,
    part_file: str,
    part_statement_index: int,
) -> FlattenedStatementPayload:
    entry: dict[str, Any] = dict(
        as_extracted_statement_payload(
            statement,
            statement_index=part_statement_index,
        )
    )

    entry["index"] = global_index
    entry["part_file"] = part_file
    entry["part_statement_index"] = part_statement_index
    return cast(FlattenedStatementPayload, entry)


def attach_part_metadata_to_partial_fixture_payload(
    statement: Mapping[str, Any],
    *,
    global_index: int,
    part_file: str,
    part_statement_index: int,
) -> dict[str, Any]:
    """Attach metadata to intentionally partial test/legacy fixture payloads.

    This compatibility helper deliberately does not return
    FlattenedStatementPayload and must not be used by production flattening.
    """
    entry = dict(statement)
    entry["index"] = global_index
    entry["part_file"] = part_file
    entry["part_statement_index"] = part_statement_index
    return entry


def flatten_statement_payloads(
    payloads: Iterable[tuple[str, Mapping[str, Any]]],
) -> FlattenedStatements:
    statements: list[FlattenedStatementPayload] = []
    processed = 0
    skipped = 0
    source_files: list[str] = []
    valid_part_names: list[str] = []

    for part_name, payload in payloads:
        response = payload.get("response")
        if not isinstance(response, list):
            logger.warning("Skipping %s: missing or non-list 'response'", part_name)
            skipped += 1
            continue

        source_file = payload.get("source_file")
        if isinstance(source_file, str) and source_file:
            source_files.append(source_file)

        processed += 1
        valid_part_names.append(part_name)
        for local_idx, item in enumerate(response):
            if not isinstance(item, dict):
                logger.warning(
                    "Skipping non-object statement in %s at response[%d]",
                    part_name,
                    local_idx,
                )
                continue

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
        skipped=skipped,
        source_files=source_files,
        valid_part_names=valid_part_names,
    )


__all__ = [
    "FlattenedStatements",
    "attach_part_metadata",
    "attach_part_metadata_to_partial_fixture_payload",
    "flatten_statement_payloads",
]
