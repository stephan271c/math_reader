"""Mechanical final statement identity and bounded source provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.tex_source.contracts import TexStatement

from .contracts import TexAuthorNumberDecision


StatementIdentitySource = Literal["llm", "tex_paired", "tex_standalone"]


def _llm_label(raw: str | None) -> str | None:
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


@dataclass(frozen=True, slots=True)
class StatementIdentityDecision:
    canonical_type: str
    canonical_author_label: str | None
    source: StatementIdentitySource
    tex_id: str | None
    tex_index: int | None
    llm_stable_id: str | None
    llm_index: int | None
    original_llm_type: str | None
    original_llm_author_label: str | None
    tex_source_environment: str | None
    tex_source_title: str | None
    tex_display_type: str | None
    tex_type_mapping: str | None
    tex_author_number: TexAuthorNumberDecision | None

    def __post_init__(self) -> None:
        if normalize_type(self.canonical_type) != self.canonical_type:
            raise ValueError("final statement type must be canonical")
        if self.source == "llm":
            if self.tex_id is not None or self.tex_index is not None:
                raise ValueError("LLM-only identity cannot carry TeX ownership")
            if self.llm_stable_id is None or self.llm_index is None:
                raise ValueError("LLM-only identity requires its LLM provenance")
            if self.tex_author_number is not None:
                raise ValueError("LLM-only identity cannot carry TeX numbering")
        else:
            if (
                self.tex_id is None
                or self.tex_index is None
                or self.tex_author_number is None
            ):
                raise ValueError("TeX-owned identity requires admitted TeX provenance")
            if self.source == "tex_paired" and (
                self.llm_stable_id is None or self.llm_index is None
            ):
                raise ValueError("paired TeX identity requires LLM provenance")
            if self.source == "tex_standalone" and (
                self.llm_stable_id is not None or self.llm_index is not None
            ):
                raise ValueError("standalone TeX identity cannot claim an LLM row")

    def to_payload(self) -> dict[str, object]:
        return {
            "canonical_type": self.canonical_type,
            "canonical_author_label": self.canonical_author_label,
            "source": self.source,
            "tex_id": self.tex_id,
            "tex_index": self.tex_index,
            "llm_stable_id": self.llm_stable_id,
            "llm_index": self.llm_index,
            "original_llm_type": self.original_llm_type,
            "original_llm_author_label": self.original_llm_author_label,
            "tex_source_environment": self.tex_source_environment,
            "tex_source_title": self.tex_source_title,
            "tex_display_type": self.tex_display_type,
            "tex_type_mapping": self.tex_type_mapping,
            "tex_author_number": (
                self.tex_author_number.to_payload()
                if self.tex_author_number is not None
                else None
            ),
        }


def llm_identity(
    *,
    llm_index: int,
    llm_stable_id: str,
    llm_type: str,
    llm_author_label: str | None,
) -> StatementIdentityDecision:
    return StatementIdentityDecision(
        canonical_type=normalize_type(llm_type) or "other",
        canonical_author_label=_llm_label(llm_author_label),
        source="llm",
        tex_id=None,
        tex_index=None,
        llm_stable_id=llm_stable_id,
        llm_index=llm_index,
        original_llm_type=llm_type,
        original_llm_author_label=llm_author_label,
        tex_source_environment=None,
        tex_source_title=None,
        tex_display_type=None,
        tex_type_mapping=None,
        tex_author_number=None,
    )


def tex_identity(
    statement: TexStatement,
    *,
    tex_index: int,
    author_number: TexAuthorNumberDecision,
    llm_index: int | None = None,
    llm_stable_id: str | None = None,
    llm_type: str | None = None,
    llm_author_label: str | None = None,
) -> StatementIdentityDecision:
    if author_number.state == "known":
        canonical_label = author_number.value
    elif author_number.state == "unnumbered":
        canonical_label = None
    else:
        canonical_label = (
            _llm_label(llm_author_label) if llm_index is not None else None
        )
    return StatementIdentityDecision(
        canonical_type=statement.canonical_type,
        canonical_author_label=canonical_label,
        source="tex_paired" if llm_index is not None else "tex_standalone",
        tex_id=statement.tex_id,
        tex_index=tex_index,
        llm_stable_id=llm_stable_id,
        llm_index=llm_index,
        original_llm_type=llm_type,
        original_llm_author_label=llm_author_label,
        tex_source_environment=statement.source_environment,
        tex_source_title=statement.source_title,
        tex_display_type=statement.display_type,
        tex_type_mapping=statement.type_mapping,
        tex_author_number=author_number,
    )


__all__ = [
    "StatementIdentityDecision",
    "StatementIdentitySource",
    "llm_identity",
    "tex_identity",
]
