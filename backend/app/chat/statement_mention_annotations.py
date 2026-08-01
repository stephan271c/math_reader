"""Build and append backend-owned statement mention annotations."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.assistant_payloads import (
    AssistantStatementMentionAnnotationsData,
    AssistantStatementMentionOccurrence,
    AssistantStatementMentionResolution,
)
from app.chat.context.assistant_metadata import (
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantUiPartV2,
)
from app.statement_index.context import statement_display_name
from app.statement_index.mentions import (
    python_span_to_utf16,
    resolve_statement_name_occurrences,
    statement_name_registry_from_document_records,
)
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.resolution import (
    StatementNameRegistryEntry,
    StatementNameResolution,
)
from app.statement_index.schemas import DocumentStatementIndexRecord


def build_statement_mention_annotations_part(
    *,
    ui_parts: Sequence[AssistantUiPartV2],
    records: Sequence[DocumentStatementIndexRecord],
) -> AssistantStatementMentionAnnotationsPart:
    """Resolve actual ordered assistant text parts into one immutable data part."""

    return build_statement_mention_annotations_part_from_registry(
        ui_parts=ui_parts,
        registry=statement_name_registry_from_document_records(records),
    )


def build_statement_mention_annotations_part_from_registry(
    *,
    ui_parts: Sequence[AssistantUiPartV2],
    registry: tuple[
        StatementNameRegistryEntry[DocumentStatementIndexRecord],
        ...,
    ],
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
                    resolution=_project_resolution(resolution),
                )
            )
    return AssistantStatementMentionAnnotationsPart(
        type="data-statement-mention-annotations",
        data=AssistantStatementMentionAnnotationsData(occurrences=tuple(occurrences)),
    )


async def append_statement_mention_annotations(
    *,
    session: AsyncSession,
    document_id: UUID,
    ui_parts: Sequence[AssistantUiPartV2],
) -> tuple[tuple[AssistantUiPartV2, ...], AssistantStatementMentionAnnotationsPart]:
    """Load one registry and append its completed resolution result."""

    records = await StatementIndexRepository(session).list_document_statement_records(
        document_id=document_id
    )
    annotation_part = build_statement_mention_annotations_part(
        ui_parts=ui_parts,
        records=records,
    )
    return (*ui_parts, annotation_part), annotation_part


def _project_resolution(
    resolution: StatementNameResolution[DocumentStatementIndexRecord],
) -> AssistantStatementMentionResolution:
    return AssistantStatementMentionResolution(
        method=resolution.method,
        matched_label_kind=resolution.matched_label_kind,
        label_normalization_tier=resolution.label_normalization_tier,
        canonical_type=resolution.canonical_type,
        matched_alias=resolution.matched_alias,
        type_edit_distance=resolution.type_edit_distance,
        type_match_method=resolution.type_match_method,
        candidate_count=resolution.candidate_count,
        tied_candidate_count=resolution.tied_candidate_count,
        ambiguous=resolution.ambiguous,
        tie_breaker=resolution.tie_breaker,
        alternatives=resolution.alternatives,
    )
