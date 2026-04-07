from __future__ import annotations

from uuid import UUID, uuid4

from app.tasks.document_ocr import enqueue_document_ocr, process_document_ocr_task


def test_enqueue_document_ocr_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue):
        captured["args"] = args
        captured["queue"] = queue

    monkeypatch.setattr(process_document_ocr_task, "apply_async", fake_apply_async)

    document_id = uuid4()
    enqueue_document_ocr(document_id)

    assert captured["args"] == [str(document_id)]
    assert captured["queue"] == "math_reader.ocr"


def test_process_document_ocr_task_invokes_service(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeService:
        def __init__(self, session_factory, *, settings, runtime_manager) -> None:
            captured["session_factory"] = session_factory
            captured["settings"] = settings
            captured["runtime_manager"] = runtime_manager

        async def process_document(self, document_id: UUID) -> None:
            captured["document_id"] = document_id

    monkeypatch.setattr("app.tasks.document_ocr.DocumentOcrService", _FakeService)

    document_id = uuid4()
    process_document_ocr_task.run(str(document_id))

    assert captured["document_id"] == document_id
