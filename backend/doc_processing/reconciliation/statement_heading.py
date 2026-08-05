"""Prepared-scope authority for linked statement heading evidence."""

from __future__ import annotations

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchScope,
)
from doc_processing.text_spans import TextSpan

from .location import OcrLocationIndex


def localized_statement_heading(
    *,
    span: TextSpan | None,
    prepared_scope: PreparedStatementSearchScope | None,
    location_index: OcrLocationIndex | None,
) -> tuple[str | None, str | None]:
    """Return the enclosing heading only when its body and heading share scope."""

    if span is None or location_index is None:
        return None, None
    if prepared_scope is not None and not (
        prepared_scope.document_start <= span.start
        and span.end <= prepared_scope.document_end
    ):
        return None, None
    heading = location_index.enclosing_statement_heading(span.start, span.end)
    if heading is None:
        return None, None
    if prepared_scope is not None and not (
        prepared_scope.document_start <= heading.start < prepared_scope.document_end
    ):
        return None, None
    return heading.statement_type, heading.label


__all__ = ["localized_statement_heading"]
