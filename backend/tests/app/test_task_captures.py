from __future__ import annotations

from uuid import uuid4

import pytest

from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigReferencePayload,
)
from app.llm_registry.contracts import ProviderModelRef
from tests.app.extraction_reference_fixtures import emergency_extraction_reference
from tests.app.task_captures import CapturedDocumentTasks


_GENERATION_ID = uuid4()
_REFERENCE = ExtractionConfigReference(
    model_ref=ProviderModelRef(
        provider_slug="openai",
        remote_model_id="gpt-test",
    ),
    chunk_limit=1000,
    api_protocol="chat_completions",
    reasoning_control_kind=None,
)
_REFERENCE_KEY = "openai:gpt-test"


@pytest.mark.parametrize(
    ("reference", "expected_model_ref"),
    [
        pytest.param(
            _REFERENCE,
            _REFERENCE_KEY,
            id="typed symbolic reference",
        ),
        pytest.param(
            _REFERENCE.to_task_arg(),
            _REFERENCE_KEY,
            id="serialized symbolic reference",
        ),
        pytest.param(
            emergency_extraction_reference().to_task_arg(),
            _REFERENCE_KEY,
            id="serialized fixture reference",
        ),
        pytest.param(None, None, id="null reference"),
    ],
)
def test_captured_tasks_report_symbolic_model_for_typed_and_serialized_references(
    reference: ExtractionConfigReferencePayload | ExtractionConfigReference | None,
    expected_model_ref: str | None,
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

    assert captures.ocr_calls[0].extraction_model_ref == expected_model_ref
    assert captures.ocr_calls[0].expected_generation_id == str(_GENERATION_ID)
    assert captures.ocr_calls[0].parent_request_id == "ocr-parent"
    assert captures.ocr_calls[0].thread_id == 11
    assert captures.statement_calls[0].extraction_model_ref == expected_model_ref
    assert captures.statement_calls[0].expected_generation_id == str(_GENERATION_ID)
    assert captures.statement_calls[0].parent_request_id == "statement-parent"
    assert captures.statement_calls[0].thread_id == 12
    assert captures.ocr_payloads() == [("ocr-document", expected_model_ref)]
    assert captures.statement_payloads() == [("statement-document", expected_model_ref)]
