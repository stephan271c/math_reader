"""Generated-context event for statements explicitly mentioned by the user."""

from __future__ import annotations

from app.chat.context.generated_snapshots import MentionedStatementsContextSnapshot
from app.chat.context.generated_types import GeneratedContextMessageDraft


def mentioned_statements_draft(
    snapshot: MentionedStatementsContextSnapshot | None,
) -> GeneratedContextMessageDraft | None:
    """Build a mentioned-statements context row only when mentions exist."""

    if snapshot is None:
        return None
    return GeneratedContextMessageDraft(
        snapshot=snapshot,
        content=snapshot.render(),
    )
