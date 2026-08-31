"""Build and append backend-owned statement mention annotations."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.assistant_payloads import (
    AssistantStatementMentionAnnotationsData,
    AssistantStatementMentionOccurrence,
)
from app.chat.context.assistant_metadata import (
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantUiPart,
)
from app.statement_index.context import statement_display_name
from app.statement_index.mentions import (
    python_span_to_utf16,
    resolve_statement_name_occurrences,
    statement_name_registry_from_document_records,
)
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.resolution import StatementNameRegistryEntry
from app.statement_index.schemas import DocumentStatementIndexRecord


def build_mention_annotations(
    *,
    ui_parts: Sequence[AssistantUiPart],
    records: Sequence[DocumentStatementIndexRecord],
    part_id: str | None = None,
) -> AssistantStatementMentionAnnotationsPart:
    """Resolve actual ordered assistant text parts into one immutable data part."""

    return build_mention_annotations_from_registry(
        ui_parts=ui_parts,
        registry=statement_name_registry_from_document_records(records),
        part_id=part_id,
    )


def build_mention_annotations_from_registry(
    *,
    ui_parts: Sequence[AssistantUiPart],
    registry: tuple[
        StatementNameRegistryEntry[DocumentStatementIndexRecord],
        ...,
    ],
    part_id: str | None = None,
) -> AssistantStatementMentionAnnotationsPart:
    occurrences: list[AssistantStatementMentionOccurrence] = []
    for text_part_index, part in enumerate(ui_parts):
        if not isinstance(part, AssistantTextPart) or not part.text:
            continue
        for occurrence in resolve_statement_name_occurrences(part.text, registry):
            start_utf16, end_utf16 = python_span_to_utf16(
                part.text,
                start=occurrence.start,
                end=occurrence.end,
            )
            resolution = occurrence.resolution
            target = resolution.target.statement
            occurrences.append(
                AssistantStatementMentionOccurrence(
                    text_part_index=text_part_index,
                    start_utf16=start_utf16,
                    end_utf16=end_utf16,
                    overlap_group=occurrence.overlap_group,
                    statement_index=resolution.statement_index,
                    statement_name=statement_display_name(target),
                    snippet=target.statement_text,
                )
            )
    return AssistantStatementMentionAnnotationsPart(
        id=part_id,
        type="data-statement-mention-annotations",
        data=AssistantStatementMentionAnnotationsData(occurrences=tuple(occurrences)),
    )


async def append_statement_mention_annotations(
    *,
    session: AsyncSession,
    document_id: UUID,
    ui_parts: Sequence[AssistantUiPart],
    part_id: str | None = None,
) -> tuple[tuple[AssistantUiPart, ...], AssistantStatementMentionAnnotationsPart]:
    """Load one registry and append its completed resolution result."""

    records = await StatementIndexQueries(session).list_document_statement_records(
        document_id=document_id
    )
    annotation_part = build_mention_annotations(
        ui_parts=ui_parts,
        records=records,
        part_id=part_id,
    )
    return (*ui_parts, annotation_part), annotation_part
