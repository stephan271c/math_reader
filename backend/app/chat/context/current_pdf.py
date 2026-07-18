"""Current-PDF metadata contract for generated chat context.

The context stores the visible PDF identity plus optional resolved page context.
The generic metadata parser rejects document-id disagreement; event-specific
parsers may construct this value from separately validated payload fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from app.chat.context.metadata_coercion import coerce_current_pdf_page_context
from app.chat.context.page_context import PageContextKey, current_page_context_key
from app.chat.context.types import CurrentPdfPageContext

CurrentPdfContextKey = tuple[
    str | None,
    str | None,
    PageContextKey,
]


@dataclass(frozen=True, slots=True)
class CurrentPdfContext:
    """Normalized current-PDF state persisted in reading-position context rows."""

    name: str | None = None
    document_id: str | None = None
    page: CurrentPdfPageContext | None = None

    @classmethod
    def from_metadata(cls, value: object) -> Self | None:
        """Parse untrusted metadata and reject document-id disagreement with page."""
        if not isinstance(value, Mapping):
            return None

        raw_name = value.get("name")
        if raw_name is not None and not isinstance(raw_name, str):
            return None
        name = raw_name if isinstance(raw_name, str) else None

        raw_document_id = value.get("document_id")
        if raw_document_id is not None and not isinstance(raw_document_id, str):
            return None
        document_id = raw_document_id if isinstance(raw_document_id, str) else None

        raw_page = value.get("page")
        if raw_page is None:
            page = None
        else:
            page = coerce_current_pdf_page_context(raw_page)
            if page is None:
                return None

        if page is not None:
            page_document_id = page["document_id"]
            if document_id is None:
                document_id = page_document_id
            elif document_id != page_document_id:
                return None

        return cls(name=name, document_id=document_id, page=page)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "document_id": self.document_id,
            "page": dict(self.page) if self.page is not None else None,
        }

    def key(self) -> CurrentPdfContextKey:
        document_id = self.document_id
        if document_id is None and self.page is not None:
            document_id = self.page["document_id"]
        return (
            self.name,
            document_id,
            current_page_context_key(self.page),
        )

    def is_empty(self) -> bool:
        return self.key() == empty_current_pdf_context_key()


class CurrentPdfStateInvariantError(RuntimeError):
    """Raised when canonical persisted current-PDF metadata cannot be hydrated."""


def current_pdf_state_from_metadata(
    value: object,
    *,
    context: str | None = None,
) -> CurrentPdfContext:
    """Hydrate present application-written current-PDF metadata or fail loudly."""

    try:
        if not isinstance(value, Mapping):
            raise TypeError("current PDF state metadata must be an object")
        raw_name = value["name"]
        raw_document_id = value["document_id"]
        raw_page = value["page"]
        if raw_name is not None and not isinstance(raw_name, str):
            raise TypeError("current PDF name must be a string or null")
        if raw_document_id is not None and not isinstance(raw_document_id, str):
            raise TypeError("current PDF document ID must be a string or null")
        if raw_page is not None and not isinstance(raw_page, Mapping):
            raise TypeError("current PDF page must be an object or null")

        page = None if raw_page is None else coerce_current_pdf_page_context(raw_page)
        if raw_page is not None and page is None:
            raise TypeError("current PDF page metadata is invalid")

        page_document_id = None if page is None else page["document_id"]
        if (
            raw_document_id is not None
            and page_document_id is not None
            and raw_document_id != page_document_id
        ):
            raise ValueError("current PDF and page document IDs disagree")
    except (KeyError, TypeError, ValueError) as exc:
        location = "" if context is None else f" for {context}"
        raise CurrentPdfStateInvariantError(
            f"Persisted current PDF state metadata is invalid{location}."
        ) from exc

    return CurrentPdfContext(
        name=raw_name,
        document_id=(
            raw_document_id if raw_document_id is not None else page_document_id
        ),
        page=page,
    )


def empty_current_pdf_context_key() -> CurrentPdfContextKey:
    return (None, None, current_page_context_key(None))
