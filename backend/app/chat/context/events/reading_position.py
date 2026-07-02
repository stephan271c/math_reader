"""Generated-context event for the PDF/page visible at the human turn.

The payload stores both the current PDF identity and optional page window so
replay can reconstruct the same reading-position guidance for the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from uuid import UUID

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_metadata import (
    ReadingPositionContextMetadata,
    coerce_reading_position_metadata,
    reading_position_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.metadata_coercion import coerce_current_pdf_page_context
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.rendering import (
    render_reading_position_context as render_page_reading_position_context,
)

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


def render_reading_position_context(current_pdf: CurrentPdfContext) -> str | None:
    """Render model guidance for the current PDF when it has a usable identity."""

    return render_page_reading_position_context(
        current_pdf_name=current_pdf.name,
        current_pdf_document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def reading_position_draft(
    current_pdf: CurrentPdfContext,
    *,
    include: bool,
) -> GeneratedContextMessageDraft | None:
    """Build a reading-position row when upstream decides it is worth repeating."""

    if not include:
        return None
    content = render_reading_position_context(current_pdf)
    if content is None:
        return None
    return GeneratedContextMessageDraft(
        event="reading_position",
        content=content,
        metadata_json=reading_position_context_metadata(
            current_pdf_name=current_pdf.name,
            document_id=current_pdf.document_id,
            page=current_pdf.page,
        ),
    )


def parse_reading_position_context_metadata(
    payload: object,
) -> ReadingPositionContextMetadata:
    """Validate the two-part reading-position metadata payload."""

    if not isinstance(payload, Mapping):
        raise GeneratedContextMetadataParseError(
            "reading_position generated context metadata must be an object"
        )
    if "reading_position" not in payload:
        raise GeneratedContextMetadataParseError(
            "reading_position generated context metadata is missing reading_position"
        )
    if "current_pdf_page" not in payload:
        raise GeneratedContextMetadataParseError(
            "reading_position generated context metadata is missing current_pdf_page"
        )
    if frozenset(payload) != frozenset(("reading_position", "current_pdf_page")):
        raise GeneratedContextMetadataParseError(
            "reading_position generated context metadata has invalid keys"
        )

    reading_position = coerce_reading_position_metadata(payload["reading_position"])
    if reading_position is None:
        raise GeneratedContextMetadataParseError(
            "reading_position generated context metadata has malformed reading_position"
        )

    raw_page = payload["current_pdf_page"]
    if raw_page is None:
        # A visible document can be known before the page-to-markdown window is
        # available; replay still preserves that document-level context.
        current_pdf_page = None
    else:
        current_pdf_page = coerce_current_pdf_page_context(raw_page)
        if current_pdf_page is None:
            raise GeneratedContextMetadataParseError(
                "reading_position generated context metadata has malformed "
                "current_pdf_page"
            )

    return {
        "reading_position": reading_position,
        "current_pdf_page": current_pdf_page,
    }


def parse_reading_position_generated_context_record(
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    """Rehydrate one persisted reading-position generated-context row."""

    from app.chat.context.generated_records import ReadingPositionGeneratedContext

    metadata = parse_reading_position_context_metadata(payload)
    reading_position = metadata["reading_position"]
    return ReadingPositionGeneratedContext(
        event="reading_position",
        human_message_id=human_message_id,
        metadata_json=metadata,
        current_pdf=CurrentPdfContext(
            name=reading_position["current_pdf_name"],
            document_id=reading_position["document_id"],
            page=metadata["current_pdf_page"],
        ),
    )


def current_pdf_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> CurrentPdfContext:
    """Return the current-PDF context only from a reading-position record."""

    from app.chat.context.generated_records import (
        GeneratedContextInvariantError,
        ReadingPositionGeneratedContext,
    )

    if not isinstance(record, ReadingPositionGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected reading_position generated context, got {record.event!r}."
        )
    return record.current_pdf
