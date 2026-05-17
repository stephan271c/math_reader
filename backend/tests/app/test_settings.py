from __future__ import annotations

import pytest

from app.core.config import Settings


def test_worker_queue_name_defaults_to_legacy_ocr_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOCUMENT_PIPELINE_QUEUE_NAME", raising=False)
    monkeypatch.delenv("OCR_QUEUE_NAME", raising=False)

    assert Settings(_env_file=None).worker_queue_name == "math_reader.ocr"


def test_worker_queue_name_uses_legacy_ocr_queue_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOCUMENT_PIPELINE_QUEUE_NAME", raising=False)
    monkeypatch.setenv("OCR_QUEUE_NAME", "legacy.queue")

    assert Settings(_env_file=None).worker_queue_name == "legacy.queue"


def test_worker_queue_name_prefers_document_pipeline_queue_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCUMENT_PIPELINE_QUEUE_NAME", "pipeline.queue")
    monkeypatch.setenv("OCR_QUEUE_NAME", "legacy.queue")

    assert Settings(_env_file=None).worker_queue_name == "pipeline.queue"
