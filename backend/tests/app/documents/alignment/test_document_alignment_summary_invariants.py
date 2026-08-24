"""Regression tests for removing persisted alignment page/build summaries."""

from __future__ import annotations

from uuid import uuid4

from app.documents.models import DocumentAlignmentPage
from tests.app.documents.alignment.factories import current_alignment_page


def test_alignment_page_model_has_no_materialized_build_report_columns() -> None:
    obsolete = {
        "pdf_line_count",
        "mapped_line_count",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "confidence",
    }

    assert obsolete.isdisjoint(DocumentAlignmentPage.__table__.columns.keys())


def test_current_alignment_payload_does_not_persist_summary_or_policy_metadata() -> (
    None
):
    page = current_alignment_page(document_id=uuid4())

    assert page.alignment_json == {
        "version": 6,
        "mappings": [
            {
                "markdown_start": 0,
                "markdown_end": 16,
                "global_pdf_line_index": 0,
            }
        ],
    }
