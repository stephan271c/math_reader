"""Immutable current-PDF domain values and their exact JSON boundary DTOs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple, Self, TypedDict, cast

from app.chat.context.metadata_coercion import is_strict_int

type CurrentPdfMarkdownConfidence = Literal["high", "medium"]


class CurrentPdfMarkdownLineWindowMetadata(TypedDict):
    start_line: int
    end_line: int
    confidence: CurrentPdfMarkdownConfidence


class CurrentPdfPageMetadata(TypedDict):
    page_index: int
    markdown_window: CurrentPdfMarkdownLineWindowMetadata | None


class CurrentPdfContextMetadata(TypedDict):
    name: str | None
    reference: str | None
    document_id: str | None
    page: CurrentPdfPageMetadata | None


class CurrentPdfContextKey(NamedTuple):
    """Reading-position facts that are meaningful for sparse event generation."""

    document_id: str | None
    reference: str | None
    page_index: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None


@dataclass(frozen=True, slots=True)
class CurrentPdfMarkdownLineWindow:
    """One complete inclusive one-indexed OCR markdown line window."""

    start_line: int
    end_line: int
    confidence: CurrentPdfMarkdownConfidence

    def __post_init__(self) -> None:
        if not is_strict_int(self.start_line) or self.start_line < 1:
            raise ValueError("current PDF markdown start line must be positive")
        if not is_strict_int(self.end_line) or self.end_line < self.start_line:
            raise ValueError(
                "current PDF markdown end line must be at least the start line"
            )
        if self.confidence not in {"high", "medium"}:
            raise ValueError("current PDF markdown confidence must be high or medium")

    def to_metadata(self) -> CurrentPdfMarkdownLineWindowMetadata:
        return {
            "start_line": self.start_line,
            "end_line": self.end_line,
            "confidence": self.confidence,
        }

    @classmethod
    def _from_metadata(cls, value: object) -> Self:
        if not isinstance(value, Mapping) or frozenset(value) != {
            "start_line",
            "end_line",
            "confidence",
        }:
            raise TypeError("markdown_window must have the exact canonical keys")
        start_line = value["start_line"]
        end_line = value["end_line"]
        confidence = value["confidence"]
        if not is_strict_int(start_line) or not is_strict_int(end_line):
            raise TypeError("markdown window lines must be strict integers")
        if confidence not in {"high", "medium"}:
            raise TypeError("markdown window confidence must be high or medium")
        return cls(
            start_line=start_line,
            end_line=end_line,
            confidence=cast(CurrentPdfMarkdownConfidence, confidence),
        )


@dataclass(frozen=True, slots=True)
class CurrentPdfPage:
    """Zero-based visible page with one atomic optional markdown mapping."""

    page_index: int
    markdown_window: CurrentPdfMarkdownLineWindow | None

    def __post_init__(self) -> None:
        if not is_strict_int(self.page_index) or self.page_index < 0:
            raise ValueError("current PDF page index must be a non-negative integer")
        if self.markdown_window is not None and not isinstance(
            self.markdown_window, CurrentPdfMarkdownLineWindow
        ):
            raise TypeError("current PDF markdown window has an invalid type")

    @property
    def page_number(self) -> int:
        return self.page_index + 1

    def to_metadata(self) -> CurrentPdfPageMetadata:
        return {
            "page_index": self.page_index,
            "markdown_window": (
                None
                if self.markdown_window is None
                else self.markdown_window.to_metadata()
            ),
        }

    @classmethod
    def _from_metadata(cls, value: object) -> Self:
        if not isinstance(value, Mapping) or frozenset(value) != {
            "page_index",
            "markdown_window",
        }:
            raise TypeError("current PDF page must have the exact canonical keys")
        page_index = value["page_index"]
        if not is_strict_int(page_index):
            raise TypeError("current PDF page index must be a strict integer")
        raw_window = value["markdown_window"]
        return cls(
            page_index=page_index,
            markdown_window=(
                None
                if raw_window is None
                else CurrentPdfMarkdownLineWindow._from_metadata(raw_window)
            ),
        )


@dataclass(frozen=True, slots=True)
class CurrentPdfContext:
    """One deeply immutable current-document and visible-page value."""

    name: str | None = None
    reference: str | None = None
    document_id: str | None = None
    page: CurrentPdfPage | None = None

    def __post_init__(self) -> None:
        if self.name is not None and not isinstance(self.name, str):
            raise TypeError("current PDF name must be a string or None")
        if self.reference is not None and not isinstance(self.reference, str):
            raise TypeError("current PDF reference must be a string or None")
        if self.document_id is not None and not isinstance(self.document_id, str):
            raise TypeError("current PDF document ID must be a string or None")
        if self.page is not None and self.document_id is None:
            raise ValueError("a current PDF page requires an enclosing document ID")
        if self.page is not None and not isinstance(self.page, CurrentPdfPage):
            raise TypeError("current PDF page has an invalid type")

    def to_metadata(self) -> CurrentPdfContextMetadata:
        return {
            "name": self.name,
            "reference": self.reference,
            "document_id": self.document_id,
            "page": None if self.page is None else self.page.to_metadata(),
        }

    @classmethod
    def from_metadata(
        cls,
        value: object,
        *,
        context: str | None = None,
    ) -> Self:
        """Mechanically hydrate the sole supported application-written DTO."""

        try:
            if not isinstance(value, Mapping) or frozenset(value) != {
                "name",
                "reference",
                "document_id",
                "page",
            }:
                raise TypeError("current PDF context must have exact canonical keys")
            name = value["name"]
            reference = value["reference"]
            document_id = value["document_id"]
            if name is not None and not isinstance(name, str):
                raise TypeError("current PDF name must be a string or null")
            if reference is not None and not isinstance(reference, str):
                raise TypeError("current PDF reference must be a string or null")
            if document_id is not None and not isinstance(document_id, str):
                raise TypeError("current PDF document ID must be a string or null")
            raw_page = value["page"]
            page = None if raw_page is None else CurrentPdfPage._from_metadata(raw_page)
            return cls(
                name=name, reference=reference, document_id=document_id, page=page
            )
        except (KeyError, TypeError, ValueError) as exc:
            location = "" if context is None else f" for {context}"
            raise CurrentPdfStateInvariantError(
                f"Persisted current PDF context metadata is invalid{location}."
            ) from exc

    def key(self) -> CurrentPdfContextKey:
        if self.page is None:
            return CurrentPdfContextKey(
                self.document_id, self.reference, None, None, None
            )
        window = self.page.markdown_window
        return CurrentPdfContextKey(
            self.document_id,
            self.reference,
            self.page.page_index,
            None if window is None else window.start_line,
            None if window is None else window.end_line,
        )

    def is_empty(self) -> bool:
        return self.document_id is None and self.page is None


class CurrentPdfStateInvariantError(RuntimeError):
    """Raised when canonical persisted current-PDF metadata cannot hydrate."""
