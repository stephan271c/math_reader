"""Regression tests for removing persisted alignment page/build summaries."""

from __future__ import annotations

from uuid import uuid4

from app.documents.models import DocumentAlignmentPage
from doc_processing.selection.shards import AlignmentPageSummary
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


def test_build_time_summary_remains_a_valid_non_durable_diagnostic() -> None:
    summary = AlignmentPageSummary(
        page_index=0,
        mapped_line_count=1,
        markdown_start_offset=0,
        markdown_end_offset=16,
        markdown_start_line=1,
        markdown_end_line=1,
        confidence="high",
    )

    assert summary.is_mapped is True
    assert (
        "confidence" not in current_alignment_page(document_id=uuid4()).alignment_json
    )
