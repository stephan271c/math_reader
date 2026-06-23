from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.chat.context.generated_metadata import (
    MentionedStatementsContextMetadata,
    coerce_mentioned_statement_contexts,
    mentioned_statements_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.rendering import render_mentioned_statements_context
from app.statement_index.types import MentionedStatementContext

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


def coerce_mentioned_statements_context_metadata(
    payload: object,
) -> MentionedStatementsContextMetadata | None:
    if not isinstance(payload, dict) or "mentioned_statements" not in payload:
        return None
    raw_statements = payload.get("mentioned_statements")
    if not isinstance(raw_statements, list):
        return None
    statements = coerce_mentioned_statement_contexts(raw_statements)
    if statements is None:
        return None
    return {"mentioned_statements": list(statements)}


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
