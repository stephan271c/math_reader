"""Small internal rows for the fragment reconciliation operation."""

from __future__ import annotations

from dataclasses import dataclass

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_location import CanonicalStatementLocation
from doc_processing.matching.content import PreparedStatementContent
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import TexStatement

from .contracts import (
    StatementFragmentKind,
    StatementTextOrigin,
    TexRenderAdmissionDecision,
)
from .statement_identity import StatementIdentityDecision


@dataclass(frozen=True, slots=True)
class _LlmRow:
    index: int
    payload: FlattenedStatement
    normalized: PreparedStatementContent
    location: CanonicalStatementLocation | None

    @property
    def stable_id(self) -> str:
        return f"{self.payload.part_file}#{self.payload.part_statement_index}"

    @property
    def span(self) -> TextSpan | None:
        return self.location.span if self.location is not None else None


@dataclass(frozen=True, slots=True)
class _AdmittedTexRow:
    tex_index: int
    statement: TexStatement
    display_text: str
    normalized: PreparedStatementContent
    admission: TexRenderAdmissionDecision
    location: CanonicalStatementLocation | None

    @property
    def span(self) -> TextSpan | None:
        return self.location.span if self.location is not None else None


@dataclass(frozen=True, slots=True)
class _FinalRow:
    kind: StatementFragmentKind
    identity: StatementIdentityDecision
    statement_text: str
    origin: StatementTextOrigin
    location: CanonicalStatementLocation | None
    llm: _LlmRow | None
    tex: _AdmittedTexRow | None
    reason: str

    @property
    def span(self) -> TextSpan | None:
        return self.location.span if self.location is not None else None


__all__ = ["_AdmittedTexRow", "_FinalRow", "_LlmRow"]
