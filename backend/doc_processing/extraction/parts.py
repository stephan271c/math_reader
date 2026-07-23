"""Flatten chunk-level extraction parts into document-order statements.

Flattening is where pipeline-local statement identity is assigned. The original
part name and part-local index are retained so span enrichment can resolve text
inside the source chunk before translating to document offsets.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    FlattenedStatementPayload,
    NormalizedExtractionPayload,
    ReferenceKind,
)
from doc_processing.extraction.normalization import as_extracted_statement_payload


class ExtractionPartPayloadError(ValueError):
    """Raised when a raw extraction part fails its admission contract."""


_FLATTENED_STATEMENT_KEYS = (
    "type",
    "author_label",
    "system_number",
    "inferred",
    "statement",
    "proof",
    "equations",
    "references",
    "index",
    "part_file",
    "part_statement_index",
)

_ReferenceValue = tuple[str, ReferenceKind, str | None, str | None]


@dataclass(frozen=True, slots=True)
class FlattenedStatement(Mapping[str, object]):
    """Immutable normalized statement paired with its document-order origin."""

    type: str
    author_label: str | None
    system_number: str | None
    inferred: bool
    statement: str
    proof: str | None
    equations: tuple[str, ...]
    references: tuple[_ReferenceValue, ...]
    index: int
    part_file: str
    part_statement_index: int

    def __post_init__(self) -> None:
        as_extracted_statement_payload(
            self._extracted_payload(), statement_index=self.index
        )
        for field_name, value in (
            ("index", self.index),
            ("part_statement_index", self.part_statement_index),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"Flattened statement {field_name} must be a non-negative integer"
                )
        if not isinstance(self.part_file, str) or not self.part_file:
            raise ValueError("Flattened statement part_file must be a non-empty string")

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FlattenedStatement:
        """Admit one complete mapping without defaults or coercion."""

        actual_keys = set(payload)
        expected_keys = set(_FLATTENED_STATEMENT_KEYS)
        if actual_keys != expected_keys:
            raise ValueError(
                "Flattened statement keys mismatch: "
                f"expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
            )
        extracted = as_extracted_statement_payload(
            {key: payload[key] for key in _FLATTENED_STATEMENT_KEYS[:8]},
            statement_index=_display_index(payload.get("index")),
        )
        index = _required_non_negative_int(payload.get("index"), field_name="index")
        part_statement_index = _required_non_negative_int(
            payload.get("part_statement_index"), field_name="part_statement_index"
        )
        part_file = payload.get("part_file")
        if not isinstance(part_file, str) or not part_file:
            raise ValueError("Flattened statement part_file must be a non-empty string")
        return cls(
            type=extracted["type"],
            author_label=extracted["author_label"],
            system_number=extracted["system_number"],
            inferred=extracted["inferred"],
            statement=extracted["statement"],
            proof=extracted["proof"],
            equations=tuple(extracted["equations"]),
            references=tuple(
                (
                    reference["raw"],
                    reference["kind"],
                    reference["citation"],
                    reference["target"],
                )
                for reference in extracted["references"]
            ),
            index=index,
            part_file=part_file,
            part_statement_index=part_statement_index,
        )

    def to_payload(self) -> FlattenedStatementPayload:
        """Create the mutable response shape at an explicit mutation boundary."""

        return FlattenedStatementPayload(
            **self._extracted_payload(),
            index=self.index,
            part_file=self.part_file,
            part_statement_index=self.part_statement_index,
        )

    def _extracted_payload(self) -> ExtractedStatementPayload:
        return ExtractedStatementPayload(
            type=self.type,
            author_label=self.author_label,
            system_number=self.system_number,
            inferred=self.inferred,
            statement=self.statement,
            proof=self.proof,
            equations=list(self.equations),
            references=[
                {
                    "raw": raw,
                    "kind": kind,
                    "citation": citation,
                    "target": target,
                }
                for raw, kind, citation, target in self.references
            ],
        )

    def __getitem__(self, key: str) -> object:
        if key not in _FLATTENED_STATEMENT_KEYS:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_FLATTENED_STATEMENT_KEYS)

    def __len__(self) -> int:
        return len(_FLATTENED_STATEMENT_KEYS)


def _display_index(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else -1


def _required_non_negative_int(value: object, *, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(
            f"Flattened statement {field_name} must be a non-negative integer"
        )
    return value


def admit_flattened_statements(
    payloads: Sequence[Mapping[str, Any]],
) -> tuple[FlattenedStatement, ...]:
    """Admit a complete zero-based flattened collection exactly once."""

    statements = [FlattenedStatement.from_payload(payload) for payload in payloads]
    if [statement.index for statement in statements] != list(range(len(statements))):
        raise ValueError(
            "Flattened statement indices must be contiguous and zero-based"
        )
    return tuple(statements)


@dataclass(frozen=True, slots=True)
class FlattenedStatements:
    """Canonical extraction parts with assigned document-order statements."""

    statements: tuple[FlattenedStatement, ...]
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
) -> FlattenedStatement:
    """Attach document-order identity while preserving the chunk-local origin."""

    entry: dict[str, Any] = dict(statement)
    entry["index"] = global_index
    entry["part_file"] = part_file
    entry["part_statement_index"] = part_statement_index
    return FlattenedStatement.from_payload(entry)


def flatten_statement_payloads_strict(
    payloads: Iterable[tuple[str, NormalizedExtractionPayload]],
) -> FlattenedStatements:
    """Mechanically flatten already normalized extraction parts without reparsing."""

    statements: list[FlattenedStatement] = []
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
        statements=tuple(statements),
        processed=processed,
        skipped=0,
        source_files=source_files,
        valid_part_names=valid_part_names,
    )


__all__ = [
    "ExtractionPartPayloadError",
    "FlattenedStatement",
    "FlattenedStatements",
    "admit_flattened_statements",
    "attach_part_metadata",
    "flatten_statement_payloads_strict",
]
