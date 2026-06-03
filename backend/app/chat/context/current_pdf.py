from __future__ import annotations

from dataclasses import dataclass

from app.chat.context.types import CurrentPdfPageContext


@dataclass(frozen=True, slots=True)
class CurrentPdfContext:
    name: str | None = None
    document_id: str | None = None
    page: CurrentPdfPageContext | None = None
