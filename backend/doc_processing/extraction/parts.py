from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FlattenedStatements:
    statements: list[dict[str, Any]]
    processed: int
    skipped: int
    source_files: list[str]
    valid_part_names: list[str]


def flatten_statement_payloads(
    payloads: Iterable[tuple[str, Mapping[str, Any]]],
) -> FlattenedStatements:
    statements: list[dict[str, Any]] = []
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

            entry = dict(item)
            entry["index"] = len(statements)
            entry["part_file"] = part_name
            entry["part_statement_index"] = local_idx
            statements.append(entry)

    return FlattenedStatements(
        statements=statements,
        processed=processed,
        skipped=skipped,
        source_files=source_files,
        valid_part_names=valid_part_names,
    )
