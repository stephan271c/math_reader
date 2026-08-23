from __future__ import annotations

from uuid import uuid4

import pytest

from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReferencePayload,
    ExtractionTaskReference,
    ModelExtractionConfigReference,
)
from tests.app.extraction_reference_fixtures import emergency_extraction_reference
from tests.app.task_captures import CapturedDocumentTasks


_CONFIG_ID = uuid4()
_GENERATION_ID = uuid4()


@pytest.mark.parametrize(
    ("reference", "expected_config_id"),
    [
        pytest.param(
            ModelExtractionConfigReference(_CONFIG_ID, chunk_limit=1000),
            str(_CONFIG_ID),
            id="typed database",
        ),
        pytest.param(
            emergency_extraction_reference(),
            None,
            id="typed environment",
        ),
        pytest.param(
            ModelExtractionConfigReference(_CONFIG_ID, chunk_limit=1000).to_task_arg(),
            str(_CONFIG_ID),
            id="serialized database",
        ),
        pytest.param(
            emergency_extraction_reference().to_task_arg(),
            None,
            id="serialized environment",
        ),
        pytest.param(None, None, id="null reference"),
    ],
)
def test_captured_tasks_report_database_config_ids_for_all_reference_variants(
    reference: ExtractionConfigReferencePayload | ExtractionTaskReference | None,
    expected_config_id: str | None,
) -> None:
    captures = CapturedDocumentTasks()

    captures.record_ocr(
        "ocr-document",
        reference,
        expected_generation_id=_GENERATION_ID,
        parent_request_id="ocr-parent",
        thread_id=11,
    )
    captures.record_statements(
        "statement-document",
        reference,
        expected_generation_id=_GENERATION_ID,
        parent_request_id="statement-parent",
        thread_id=12,
    )

    assert captures.ocr_calls[0].extraction_config_id == expected_config_id
    assert captures.ocr_calls[0].expected_generation_id == str(_GENERATION_ID)
    assert captures.ocr_calls[0].parent_request_id == "ocr-parent"
    assert captures.ocr_calls[0].thread_id == 11
    assert captures.statement_calls[0].extraction_config_id == expected_config_id
    assert captures.statement_calls[0].expected_generation_id == str(_GENERATION_ID)
    assert captures.statement_calls[0].parent_request_id == "statement-parent"
    assert captures.statement_calls[0].thread_id == 12
    assert captures.ocr_payloads() == [("ocr-document", expected_config_id)]
    assert captures.statement_payloads() == [("statement-document", expected_config_id)]
