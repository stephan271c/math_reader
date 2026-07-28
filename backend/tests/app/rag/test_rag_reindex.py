from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag import reindex
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from tests.app.factories import AppTestFactory
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


def test_reindex_parser_requires_target(capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        reindex.build_parser().parse_args([])

    assert exc_info.value.code == 2
    assert "one of the arguments --document-id --all-indexable is required" in (
        capsys.readouterr().err
    )


async def test_reindex_document_id_runs_inline_under_generation_fence(
    session_factory,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    calls = []

    async def fake_process(
        document_id,
        *,
        settings,
        lease_policy,
        session_factory,
        embedding_runtime,
        run_token,
    ):
        assert settings is not None
        assert lease_policy is not None
        assert isinstance(embedding_runtime, StubEmbeddingRuntime)
        calls.append((document_id, session_factory, run_token))

    monkeypatch.setattr(reindex, "process_document_rag", fake_process)
    args = reindex.build_parser().parse_args(["--document-id", str(document_id)])

    exit_code = await reindex.run(
        args,
        settings=get_settings(),
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert exit_code == 0
    assert [call[0] for call in calls] == [document_id]
    assert calls[0][1] is session_factory
    assert isinstance(calls[0][2], UUID)


async def test_reindex_all_indexable_enqueue_filters_documents(
    session_factory,
    app_factory: AppTestFactory,
    monkeypatch,
) -> None:
    indexable_id = await app_factory.create_statement_ready_document(
        resolved_statements={
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Current row.",
                }
            ]
        }
    )
    stale_artifact_only_id = uuid4()
    no_artifact_id = uuid4()
    enqueued = []

    async with session_factory() as session:
        session.add_all(
            [
                Document(
                    id=stale_artifact_only_id,
                    title="Stale artifact only",
                    original_filename="stale.pdf",
                    file_size=10,
                    checksum_sha256="b" * 64,
                    status=DocumentStatus.ocr_ready,
                ),
                Document(
                    id=no_artifact_id,
                    title="No artifact",
                    original_filename="none.pdf",
                    file_size=10,
                    checksum_sha256="c" * 64,
                    status=DocumentStatus.ocr_ready,
                ),
                DocumentArtifact(
                    document_id=stale_artifact_only_id,
                    ocr_markdown="markdown",
                    ocr_blocks_json=[],
                ),
            ]
        )
        await session.commit()

    async def fake_enqueue_document_rag(self, document_id):
        enqueued.append(document_id)

    monkeypatch.setattr(
        DurableAdmittedRAGPhaseDispatcher,
        "dispatch",
        fake_enqueue_document_rag,
    )
    args = reindex.build_parser().parse_args(["--all-indexable", "--enqueue"])

    exit_code = await reindex.run(
        args,
        settings=get_settings(),
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert exit_code == 0
    assert enqueued == [indexable_id]
