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


class ExtractionPartPayloadError(ValueError):
    """Raised when an in-memory extraction part violates the enrichment contract."""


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


def flatten_statement_payloads_legacy_tolerant(
    payloads: Iterable[tuple[str, Mapping[str, Any]]],
) -> FlattenedStatements:
    """Flatten legacy part payloads while tolerating malformed file contents.

    Production resolver and enrichment loading must use
    ``flatten_statement_payloads_strict`` so accepted file-boundary JSON payloads
    fail fast when their statement schema is malformed.
    """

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


def _response_type_name(response: Any) -> str:
    return "missing" if response is _MISSING else type(response).__name__


_MISSING = object()


def flatten_statement_payloads_strict(
    payloads: Iterable[tuple[str, Mapping[str, Any]]],
) -> FlattenedStatements:
    statements: list[FlattenedStatementPayload] = []
    processed = 0
    source_files: list[str] = []
    valid_part_names: list[str] = []

    for part_name, payload in payloads:
        response = payload.get("response", _MISSING)
        if not isinstance(response, list):
            raise ExtractionPartPayloadError(
                f"Extraction part {part_name} payload['response'] must be a list; "
                f"got {_response_type_name(response)}"
            )

        source_file = payload.get("source_file")
        if isinstance(source_file, str) and source_file:
            source_files.append(source_file)

        processed += 1
        valid_part_names.append(part_name)
        for local_idx, item in enumerate(response):
            if not isinstance(item, Mapping):
                raise ExtractionPartPayloadError(
                    f"Extraction part {part_name} response[{local_idx}] "
                    f"must be an object; got {type(item).__name__}"
                )

            try:
                statement = attach_part_metadata(
                    item,
                    global_index=len(statements),
                    part_file=part_name,
                    part_statement_index=local_idx,
                )
            except ValueError as exc:
                raise ExtractionPartPayloadError(
                    f"Extraction part {part_name} response[{local_idx}] "
                    f"violates statement payload contract: {exc}"
                ) from exc
            statements.append(statement)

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
    "flatten_statement_payloads_legacy_tolerant",
    "flatten_statement_payloads_strict",
]
