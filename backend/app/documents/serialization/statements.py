"""Statement citation-target serialization for document API boundaries."""

from __future__ import annotations

from app.documents.schemas import (
    DocumentStatementCitationTarget,
    DocumentStatementCitationTargetRead,
    DocumentStatementLinesCitationTarget,
    DocumentStatementPdfCitationTarget,
    LineRegion,
    PdfRegion,
)
from app.statement_index.context import (
    statement_display_name,
)
from app.documents.regions import CitationPreferredTarget
from app.statement_index.schemas import StatementIndexRecord


def serialize_statement_citation_target(
    statement: StatementIndexRecord,
    *,
    target_payload: CitationPreferredTarget | None,
) -> DocumentStatementCitationTargetRead:
    """Project one statement to its preferred UI navigation geometry."""

    target: DocumentStatementCitationTarget | None
    if target_payload is None:
        target = None
    elif target_payload["kind"] == "lines":
        target = DocumentStatementLinesCitationTarget(
            kind="lines",
            regions=[LineRegion(**region) for region in target_payload["regions"]],
        )
    else:
        target = DocumentStatementPdfCitationTarget(
            kind="pdf",
            pageIndices=target_payload["pageIndices"],
            regions=[PdfRegion(**region) for region in target_payload["regions"]],
        )

    return DocumentStatementCitationTargetRead(
        document_id=statement.document_id,
        statement_index=statement.statement_index,
        name=statement_display_name(statement),
        target=target,
    )
