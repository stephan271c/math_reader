"""Validate accepted statement-index spans for RAG chunk planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from app.statement_index.schemas import (
    RAGStatementSourceRecord,
    StatementIndexRecord,
    statement_source_span_offsets,
)
from doc_processing.text_spans import TextSpan


LocationAtomSourceKind = Literal["statement", "proof"]


@dataclass(frozen=True, slots=True)
class ProtectedLocationAtom:
    """One independently supported statement or proof span for RAG planning."""

    span: TextSpan
    owner_statement_index: int
    source_kind: LocationAtomSourceKind


@dataclass(frozen=True, slots=True)
class ParsedStatementMetadata:
    """Validated accepted spans used while planning chunks."""

    index: int
    statement_span: TextSpan | None
    proof_span: TextSpan | None
    protected_atoms: tuple[ProtectedLocationAtom, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "statement_span",
            _validated_text_span(
                self.statement_span,
                field_name="statement_span",
                statement_index=self.index,
            ),
        )
        object.__setattr__(
            self,
            "proof_span",
            _validated_text_span(
                self.proof_span,
                field_name="proof_span",
                statement_index=self.index,
            ),
        )
        object.__setattr__(self, "protected_atoms", tuple(self.protected_atoms))

    @classmethod
    def from_record(
        cls,
        statement: StatementIndexRecord | RAGStatementSourceRecord,
        *,
        document_markdown: str,
    ) -> ParsedStatementMetadata:
        """Parse one app statement record without repairing persisted offsets."""

        statement_index = statement.statement_index
        markdown_start_offset, markdown_end_offset = statement_record_source_offsets(
            statement
        )
        statement_span = TextSpan.try_from_offsets(
            markdown_start_offset,
            markdown_end_offset,
            text_length=len(document_markdown),
        )
        if (
            markdown_start_offset is not None or markdown_end_offset is not None
        ) and statement_span is None:
            raise ValueError(
                f"RAG statement {statement_index} accepted Markdown range is out of "
                "current document bounds"
            )
        proof_span = _proof_span_from_record_offsets(
            statement,
            statement_index=statement_index,
            text_length=len(document_markdown),
        )
        protected_atoms = _protected_location_atoms(
            statement_index=statement_index,
            statement_span=statement_span,
            proof_span=proof_span,
        )
        return cls(
            index=statement_index,
            statement_span=statement_span,
            proof_span=proof_span,
            protected_atoms=protected_atoms,
        )


def statement_record_source_offsets(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
) -> tuple[int | None, int | None]:
    """Project offsets from the typed read model or focused RAG row."""

    if isinstance(statement, StatementIndexRecord):
        return statement_source_span_offsets(statement.source_span)
    return statement.markdown_start_offset, statement.markdown_end_offset


def statement_record_proof_source_offsets(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
) -> tuple[int | None, int | None]:
    """Project proof offsets from the typed read model or focused RAG row."""

    if isinstance(statement, StatementIndexRecord):
        return statement_source_span_offsets(statement.proof_source_span)
    return (
        statement.proof_markdown_start_offset,
        statement.proof_markdown_end_offset,
    )


def parse_statement_metadata_from_records(
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    *,
    document_markdown: str,
) -> list[ParsedStatementMetadata]:
    """Validate statement records in source order for chunk construction."""

    return [
        ParsedStatementMetadata.from_record(
            statement,
            document_markdown=document_markdown,
        )
        for statement in statement_records
    ]


def _atom_sort_key(atom: ProtectedLocationAtom) -> tuple[int, ...]:
    return (
        0 if atom.source_kind == "statement" else 1,
        atom.span.start,
        atom.span.end,
    )


def _protected_location_atoms(
    *,
    statement_index: int,
    statement_span: TextSpan | None,
    proof_span: TextSpan | None,
) -> tuple[ProtectedLocationAtom, ...]:
    """Treat every accepted statement/proof range as one atomic semantic span."""

    atoms: list[ProtectedLocationAtom] = []
    for source_kind, selected_span in (
        ("statement", statement_span),
        ("proof", proof_span),
    ):
        typed_source_kind = cast(LocationAtomSourceKind, source_kind)
        if selected_span is not None:
            atoms.append(
                ProtectedLocationAtom(
                    span=selected_span,
                    owner_statement_index=statement_index,
                    source_kind=typed_source_kind,
                )
            )
    return tuple(sorted(atoms, key=_atom_sort_key))


def _validated_text_span(
    value: TextSpan | None, *, field_name: str, statement_index: int
) -> TextSpan | None:
    """Validate zero-based half-open markdown offsets."""

    if value is None:
        return None
    if not isinstance(value, TextSpan):
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must be a TextSpan or null"
        )
    if not isinstance(value.start, int) or isinstance(value.start, bool):
        raise ValueError(
            f"RAG statement {statement_index} {field_name}.start must be an integer"
        )
    if not isinstance(value.end, int) or isinstance(value.end, bool):
        raise ValueError(
            f"RAG statement {statement_index} {field_name}.end must be an integer"
        )
    if value.start < 0:
        raise ValueError(
            f"RAG statement {statement_index} {field_name}.start must be non-negative"
        )
    if value.start >= value.end:
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must satisfy start < end"
        )
    return value


def _proof_span_from_record_offsets(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
    *,
    statement_index: int,
    text_length: int | None,
) -> TextSpan | None:
    """Parse optional proof offsets as an all-or-nothing half-open span."""

    start_field = "proof_markdown_start_offset"
    end_field = "proof_markdown_end_offset"
    start_value, end_value = statement_record_proof_source_offsets(statement)
    if start_value is None and end_value is None:
        return None
    if start_value is None or end_value is None:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must include both "
            f"{start_field} and {end_field}"
        )
    if not isinstance(start_value, int) or isinstance(start_value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {start_field} must be an integer"
        )
    if not isinstance(end_value, int) or isinstance(end_value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {end_field} must be an integer"
        )
    if start_value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {start_field} must be non-negative"
        )
    if end_value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {end_field} must be non-negative"
        )
    if start_value >= end_value:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must satisfy "
            f"{start_field} < {end_field}"
        )
    if text_length is not None and end_value > text_length:
        raise ValueError(f"RAG statement {statement_index} {end_field} is out of range")
    return TextSpan(start_value, end_value)
