"""Alignment page persistence contract."""

from __future__ import annotations

from uuid import uuid4

import app.db.models  # noqa: F401
from tests.app.documents.alignment.factories import current_alignment_page


def test_current_alignment_payload_does_not_persist_summary_or_policy_metadata() -> (
    None
):
    page = current_alignment_page(document_id=uuid4())

    assert page.alignment_json == {
        "mappings": [
            {
                "markdown_start": 0,
                "markdown_end": 16,
                "global_pdf_line_index": 0,
            }
        ],
    }
