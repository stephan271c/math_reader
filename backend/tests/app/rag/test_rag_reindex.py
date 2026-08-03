from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.observability.pipeline import PipelineTaskOutcome
from app.rag import reindex
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.rag.ownership import RAGLeasePolicy, RAGWorkRepository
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
    capsys,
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
        expected_pipeline_generation_id,
    ):
        assert settings is not None
        assert lease_policy is not None
        assert isinstance(embedding_runtime, StubEmbeddingRuntime)
        calls.append(
            (
                document_id,
                session_factory,
                run_token,
                expected_pipeline_generation_id,
            )
        )
        return PipelineTaskOutcome.COMPLETED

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
    assert isinstance(calls[0][3], UUID)
    assert capsys.readouterr().out == "Reindexed 1 document(s).\n"


async def test_reindex_all_indexable_enqueue_filters_documents(
    session_factory,
    app_factory: AppTestFactory,
    monkeypatch,
    capsys,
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

    async def fake_enqueue_document_rag(
        self,
        admission,
        *,
        parent_request_id,
    ):
        del self
        assert parent_request_id is None
        enqueued.append(admission.document.id)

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
    assert capsys.readouterr().out == "Queued 1 document(s).\n"


async def test_reindex_inline_reports_skip_instead_of_success(
    session_factory,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    monkeypatch,
    capsys,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )

    async def fake_process(*_args, **_kwargs):
        return PipelineTaskOutcome.SKIPPED

    monkeypatch.setattr(reindex, "process_document_rag", fake_process)
    args = reindex.build_parser().parse_args(["--document-id", str(document_id)])

    exit_code = await reindex.run(
        args,
        settings=get_settings(),
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert exit_code == 1
    assert capsys.readouterr().out == (
        "Reindexed 0 document(s); skipped 1 document(s).\n"
    )


async def test_reindex_enqueue_does_not_report_joined_run_as_queued(
    session_factory,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    monkeypatch,
    capsys,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    policy = RAGLeasePolicy.from_settings(get_settings())
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_failed
        first = await RAGWorkRepository(session, policy).admit(document_id)
        assert first is not None
        await session.commit()

    async def return_joined_admission(self, target_id, **_kwargs):
        return await RAGWorkRepository(self.session, policy).admit(target_id)

    async def dispatch_must_not_run(*_args, **_kwargs):
        pytest.fail("a joined run must not be presented as newly queued")

    monkeypatch.setattr(
        reindex.DocumentIngestService,
        "mark_rag_pending_for_retry",
        return_joined_admission,
    )
    monkeypatch.setattr(
        DurableAdmittedRAGPhaseDispatcher,
        "dispatch",
        dispatch_must_not_run,
    )
    args = reindex.build_parser().parse_args(
        ["--document-id", str(document_id), "--enqueue"]
    )

    exit_code = await reindex.run(
        args,
        settings=get_settings(),
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert exit_code == 1
    assert capsys.readouterr().out == "Queued 0 document(s); skipped 1 document(s).\n"
