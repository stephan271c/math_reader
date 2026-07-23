"""Typed parser-local facts for non-statement reference targets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ..contracts import ReferenceTargetKind

_PARSER_TARGET_KINDS: frozenset[ReferenceTargetKind] = frozenset(
    {
        "equation",
        "bibliography",
        "label",
        "non_math",
        "figure",
        "table",
        "section",
        "item",
    }
)

ReferenceObjectProvenance = Literal["source_registry", "aux_bibcite"]
_REFERENCE_OBJECT_PROVENANCE = frozenset({"source_registry", "aux_bibcite"})


@dataclass(frozen=True, slots=True)
class ParsedReferenceObjectFact:
    """One coherent source object before canonical occurrence expansion.

    A fact describes one semantic source object.  The extraction assembler owns
    expanding that object for repeated include occurrences and constructing the
    corresponding canonical ``TexReferenceTarget`` values.
    """

    target_kind: ReferenceTargetKind
    semantic_id: str
    source_file_rel: str
    raw_tex: str
    char_span: tuple[int, int] | None = None
    line_span: tuple[int, int] | None = None
    latex_labels: tuple[str, ...] = ()
    display_numbers: tuple[str, ...] = ()
    bibliography_key: str | None = None
    citation_marker: str | None = None
    bibliography_resolution_id: str | None = None
    provenance: ReferenceObjectProvenance = "source_registry"
    line_context: Mapping[str, str] | None = None
    content_excerpt: str | None = None

    def __post_init__(self) -> None:
        if self.provenance not in _REFERENCE_OBJECT_PROVENANCE:
            raise ValueError(
                f"unknown parser reference-object provenance: {self.provenance!r}"
            )
        if self.target_kind not in _PARSER_TARGET_KINDS:
            raise ValueError(
                f"unknown parser reference-object kind: {self.target_kind!r}"
            )
        if not self.semantic_id:
            raise ValueError("reference-object facts require a semantic identity")
        if not self.source_file_rel:
            raise ValueError("reference-object facts require a source file identity")
        if not self.raw_tex:
            raise ValueError("reference-object facts require raw source text")
        if self.char_span is not None:
            start, end = self.char_span
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end < start
            ):
                raise ValueError(
                    "reference-object facts require a valid character span"
                )
            if self.line_span is None:
                raise ValueError(
                    "reference-object character spans require exact line metadata"
                )
        if self.line_span is not None:
            line_start, line_end = self.line_span
            if (
                isinstance(line_start, bool)
                or isinstance(line_end, bool)
                or not isinstance(line_start, int)
                or not isinstance(line_end, int)
                or line_start < 1
                or line_end < line_start
            ):
                raise ValueError("reference-object facts require a valid line span")
            if self.char_span is None:
                raise ValueError("reference-object line spans require character spans")
        if any(not value for value in (*self.latex_labels, *self.display_numbers)):
            raise ValueError("reference-object labels and numbers cannot be empty")

        if self.target_kind == "equation":
            if not self.latex_labels and not self.display_numbers:
                raise ValueError("equation facts require a label or display number")
            if (
                self.bibliography_key is not None
                or self.citation_marker is not None
                or self.bibliography_resolution_id is not None
            ):
                raise ValueError("equation facts cannot carry bibliography fields")
            self._validate_provenance()
            return

        if self.target_kind == "bibliography":
            if not self.bibliography_key:
                raise ValueError("bibliography facts require a bibliography key")
            if not self.bibliography_resolution_id:
                raise ValueError(
                    "bibliography facts require a stable resolution identity"
                )
            if self.latex_labels or self.display_numbers:
                raise ValueError("bibliography facts cannot carry labels or numbers")
            self._validate_provenance()
            return

        if len(self.latex_labels) != 1:
            raise ValueError("label-object facts require exactly one source label")
        if self.display_numbers:
            raise ValueError("label-object facts cannot carry display numbers")
        if (
            self.bibliography_key is not None
            or self.citation_marker is not None
            or self.bibliography_resolution_id is not None
        ):
            raise ValueError("label-object facts cannot carry bibliography fields")
        self._validate_provenance()

    def _validate_provenance(self) -> None:
        if self.provenance == "source_registry":
            if self.char_span is None:
                raise ValueError(
                    "source-registry reference-object facts require an exact source span"
                )
            return

        if not (
            self.target_kind == "bibliography"
            and self.char_span is None
            and self.line_span is None
            and self.line_context is None
            and self.content_excerpt is None
            and self.source_file_rel == "_aux"
            and self.bibliography_key is not None
            and bool(self.citation_marker)
            and self.semantic_id == f"aux-bibliography:{self.bibliography_key}"
            and self.raw_tex == f"@aux{{{self.bibliography_key}}}"
            and self.bibliography_resolution_id
            == f"bibliography-key:{self.bibliography_key}"
        ):
            raise ValueError(
                "aux-bibcite provenance is reserved for an exact spanless "
                "AUX-only bibliography fact"
            )


__all__ = ["ParsedReferenceObjectFact", "ReferenceObjectProvenance"]
