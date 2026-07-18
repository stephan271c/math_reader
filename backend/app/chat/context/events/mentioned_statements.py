"""Generated-context event for statements explicitly mentioned by the user."""

from __future__ import annotations

from collections.abc import Sequence

from app.chat.context.generated_snapshots import MentionedStatementsContextSnapshot
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.statement_index.types import MentionedStatementSnapshot


def mentioned_statements_draft(
    statements: Sequence[MentionedStatementSnapshot],
) -> GeneratedContextMessageDraft | None:
    """Build a mentioned-statements context row only when mentions exist."""

    if not statements:
        return None
    snapshot = MentionedStatementsContextSnapshot(
        mentioned_statements=tuple(statements)
    )
    return GeneratedContextMessageDraft(
        snapshot=snapshot,
        content=snapshot.render(),
    )
