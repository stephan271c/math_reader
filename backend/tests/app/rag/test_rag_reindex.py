from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag import reindex
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements


def test_reindex_parser_requires_target(capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        reindex.build_parser().parse_args([])

    assert exc_info.value.code == 2
    assert "one of the arguments --document-id --all-indexable is required" in (
        capsys.readouterr().err
    )


async def test_reindex_document_id_runs_inline_indexing(monkeypatch) -> None:
    document_id = uuid4()
    calls = []

    class _FakeService:
        def __init__(self, session_factory) -> None:
            self.session_factory = session_factory

        async def run_rag_chunking(self, *, document_id: UUID, config):
            calls.append((document_id, config))

    monkeypatch.setattr(reindex, "RAGIndexingService", _FakeService)
    monkeypatch.setattr(
        reindex,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            app_rag_chunk_max_chars=5_000,
            app_rag_min_chunk_chars=1_250,
        ),
    )
    args = reindex.build_parser().parse_args(["--document-id", str(document_id)])

    exit_code = await reindex.run(args, session_factory=object())

    assert exit_code == 0
    assert [call[0] for call in calls] == [document_id]
    assert calls[0][1].max_chars == 5_000
    assert calls[0][1].min_chunk_chars == 1_250


async def test_reindex_all_indexable_enqueue_filters_documents(
    session_factory,
    monkeypatch,
) -> None:
    indexable_id = uuid4()
    stale_artifact_only_id = uuid4()
    no_artifact_id = uuid4()
    enqueued = []

    async with session_factory() as session:
        session.add_all(
            [
                Document(
                    id=indexable_id,
                    title="Indexable",
                    original_filename="indexable.pdf",
                    file_size=10,
                    checksum_sha256="a" * 64,
                    status=DocumentStatus.indexed,
                ),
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
                    document_id=indexable_id,
                    ocr_markdown="markdown",
                    ocr_blocks_json=[],
                ),
                DocumentArtifact(
                    document_id=stale_artifact_only_id,
                    ocr_markdown="markdown",
                    ocr_blocks_json=[],
                ),
            ]
        )
        await session.flush()
        await StatementIndexRepository(session).replace_for_document(
            document_id=indexable_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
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
            ),
            ocr_markdown="markdown",
        )
        await session.commit()

    async def fake_enqueue_document_rag(
        document_id,
        *,
        parent_request_id,
        session_factory: object,
    ) -> None:
        assert parent_request_id is None
        assert session_factory is not None
        enqueued.append(document_id)

    monkeypatch.setattr(
        reindex, "async_enqueue_document_rag", fake_enqueue_document_rag
    )
    args = reindex.build_parser().parse_args(["--all-indexable", "--enqueue"])

    exit_code = await reindex.run(args, session_factory=session_factory)

    assert exit_code == 0
    assert enqueued == [indexable_id]
