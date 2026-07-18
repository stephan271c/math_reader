"""Generated-context event for the PDF/page visible at the human turn."""

from __future__ import annotations

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_snapshots import ReadingPositionContextSnapshot
from app.chat.context.generated_types import GeneratedContextMessageDraft


def reading_position_draft(
    current_pdf: CurrentPdfContext,
    *,
    include: bool,
) -> GeneratedContextMessageDraft | None:
    """Build a reading-position row when upstream decides it is worth repeating."""

    if not include or (current_pdf.page is None and not current_pdf.document_id):
        return None
    snapshot = ReadingPositionContextSnapshot.from_current_pdf(current_pdf)
    return GeneratedContextMessageDraft(
        snapshot=snapshot,
        content=snapshot.render(),
    )
