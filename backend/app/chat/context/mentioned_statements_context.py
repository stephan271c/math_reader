"""Statement facts captured in one human-owned turn-context snapshot."""

from __future__ import annotations

from dataclasses import dataclass

from app.chat.context.rendering import render_mentioned_statements_context
from app.statement_index.types import MentionedStatementSnapshot


@dataclass(frozen=True, slots=True)
class MentionedStatementsContext:
    document_id: str
    document_title: str
    document_reference: str
    mentioned_statements: tuple[MentionedStatementSnapshot, ...]

    def __post_init__(self) -> None:
        if not self.mentioned_statements:
            raise ValueError("mentioned statement context must be non-empty")

    def render(self) -> str:
        return render_mentioned_statements_context(
            document_id=self.document_id,
            document_title=self.document_title,
            document_reference=self.document_reference,
            statements=self.mentioned_statements,
        )
