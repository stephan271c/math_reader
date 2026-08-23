"""Statement citation-target serialization for document API boundaries."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice

from app.documents.schemas import (
    CitationRegionRead,
    DocumentStatementCitationTargetRead,
)
from app.statement_index.context import (
    statement_display_name,
)
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    MAX_CITATION_TARGET_REGIONS,
)
from app.selection.geometry import StrictSelectionRect
from app.statement_index.schemas import StatementIndexRecord


def serialize_statement_citation_target(
    statement: StatementIndexRecord,
    *,
    line_regions: Iterable[AppLineRegion],
    pdf_regions: Iterable[AppPdfRegion],
) -> DocumentStatementCitationTargetRead:
    """Project one statement to its preferred UI navigation geometry."""

    drawable_lines = [region for region in line_regions if region.bbox_2d is not None]
    preferred = drawable_lines or list(pdf_regions)
    regions = [
        CitationRegionRead(
            page_index=region.page_index,
            rect=StrictSelectionRect(
                x0=region.bbox_2d[0],
                y0=region.bbox_2d[1],
                x1=region.bbox_2d[2],
                y1=region.bbox_2d[3],
            ),
        )
        for region in islice(preferred, MAX_CITATION_TARGET_REGIONS)
        if region.bbox_2d is not None
    ]

    return DocumentStatementCitationTargetRead(
        document_id=statement.document_id,
        statement_index=statement.statement_index,
        name=statement_display_name(statement),
        regions=regions,
    )
