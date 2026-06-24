from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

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
from app.chat.context.types import CurrentPdfPageContext

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord
    from app.chat.models import ChatMessage


@dataclass(frozen=True, slots=True)
class CurrentPdfRecordContext:
    name: str | None = None
    document_id: str | None = None
    page: CurrentPdfPageContext | None = None


def render_reading_position_context(current_pdf: CurrentPdfContext) -> str | None:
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


def coerce_reading_position_context_metadata(
    payload: object,
) -> ReadingPositionContextMetadata | None:
    if (
        not isinstance(payload, dict)
        or "reading_position" not in payload
        or "current_pdf_page" not in payload
    ):
        return None
    reading_position = coerce_reading_position_metadata(payload.get("reading_position"))
    if reading_position is None:
        return None
    raw_page = payload["current_pdf_page"]
    if raw_page is None:
        current_pdf_page = None
    else:
        current_pdf_page = coerce_current_pdf_page_context(raw_page)
        if current_pdf_page is None:
            return None
    return {
        "reading_position": reading_position,
        "current_pdf_page": current_pdf_page,
    }


def parse_reading_position_context_metadata(
    payload: object,
) -> ReadingPositionContextMetadata:
    if not isinstance(payload, dict):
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


def current_pdf_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> CurrentPdfRecordContext:
    from app.chat.context.generated_records import (
        GeneratedContextInvariantError,
        ReadingPositionGeneratedContext,
    )

    if not isinstance(record, ReadingPositionGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected reading_position generated context, got {record.event!r}."
        )
    current_pdf = record.current_pdf
    return CurrentPdfRecordContext(
        name=current_pdf.name,
        document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def current_pdf_page_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> CurrentPdfPageContext | None:
    from app.chat.context.generated_records import (
        GeneratedContextInvariantError,
        ReadingPositionGeneratedContext,
    )

    if not isinstance(record, ReadingPositionGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected reading_position generated context, got {record.event!r}."
        )
    return record.current_pdf.page


def current_pdf_record_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfRecordContext | None:
    from app.chat.context.generated_records import GeneratedContextRecord

    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    return current_pdf_from_generated_context_record(record)


def current_pdf_page_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfPageContext | None:
    from app.chat.context.generated_records import GeneratedContextRecord

    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    return current_pdf_page_from_generated_context_record(record)
