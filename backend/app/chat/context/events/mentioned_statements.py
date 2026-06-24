from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
from uuid import UUID

from app.chat.context.generated_metadata import (
    MentionedStatementsContextMetadata,
    mentioned_statements_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.rendering import render_mentioned_statements_context
from app.statement_index.types import (
    MentionedStatementContext,
    mentioned_statement_contexts_from_metadata,
)

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


def mentioned_statements_draft(
    statements: Sequence[MentionedStatementContext],
) -> GeneratedContextMessageDraft | None:
    if not statements:
        return None
    statement_list = list(statements)
    return GeneratedContextMessageDraft(
        event="mentioned_statements",
        content=render_mentioned_statements_context(statement_list),
        metadata_json=mentioned_statements_context_metadata(statement_list),
    )


def parse_mentioned_statements_context_metadata(
    payload: object,
) -> MentionedStatementsContextMetadata:
    if not isinstance(payload, Mapping):
        raise GeneratedContextMetadataParseError(
            "mentioned_statements generated context metadata must be an object"
        )
    if "mentioned_statements" not in payload:
        raise GeneratedContextMetadataParseError(
            "mentioned_statements generated context metadata is missing "
            "mentioned_statements"
        )
    if frozenset(payload) != frozenset(("mentioned_statements",)):
        raise GeneratedContextMetadataParseError(
            "mentioned_statements generated context metadata has invalid keys"
        )

    statements = mentioned_statement_contexts_from_metadata(
        payload["mentioned_statements"]
    )
    if statements is None:
        raise GeneratedContextMetadataParseError(
            "mentioned_statements generated context metadata has malformed "
            "mentioned_statements"
        )
    return mentioned_statements_context_metadata(statements)


def parse_mentioned_statements_generated_context_record(
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    from app.chat.context.generated_records import MentionedStatementsGeneratedContext

    metadata = parse_mentioned_statements_context_metadata(payload)
    return MentionedStatementsGeneratedContext(
        event="mentioned_statements",
        human_message_id=human_message_id,
        metadata_json=metadata,
        mentioned_statements=tuple(metadata["mentioned_statements"]),
    )


def mentioned_statements_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> tuple[MentionedStatementContext, ...]:
    from app.chat.context.generated_records import (
        GeneratedContextInvariantError,
        MentionedStatementsGeneratedContext,
    )

    if not isinstance(record, MentionedStatementsGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected mentioned_statements generated context, got {record.event!r}."
        )
    return record.mentioned_statements
