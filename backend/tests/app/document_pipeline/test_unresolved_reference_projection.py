from __future__ import annotations

from uuid import uuid4

from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.statements import StatementExtractionService
from app.statement_index.queries import StatementIndexQueries
from doc_processing.extraction.contracts import StatementPipelineConfig
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document
from tests.app.statement_pipeline_fakes import build_statement_pipeline_result
from tests.ocr_fixtures import canonical_ocr_payload


async def test_statement_extraction_projects_unresolved_reference_losses(
    session_factory,
    monkeypatch,
) -> None:
    markdown = "# Doc\n\nStatement text.\n\nUnresolved reference statement."
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks=canonical_ocr_payload(markdown, index=1),
        alignment_ready=True,
    )

    async def fake_run_statement_pipeline_async(**kwargs):
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 2},
                "resolved_statements": {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "statement": "Statement text.",
                            "markdown_start_offset": markdown.index("Statement text."),
                            "markdown_end_offset": markdown.index("Statement text.")
                            + len("Statement text."),
                            "references": [{"raw": "Theorem 1", "resolved_index": 0}],
                        },
                        {
                            "index": 1,
                            "type": "Lemma",
                            "author_label": "2",
                            "system_number": "2",
                            "statement": "Unresolved reference statement.",
                            "markdown_start_offset": markdown.index(
                                "Unresolved reference statement."
                            ),
                            "markdown_end_offset": markdown.index(
                                "Unresolved reference statement."
                            )
                            + len("Unresolved reference statement."),
                            "references": [
                                {"raw": "Theorem 9", "resolved_index": None}
                            ],
                        },
                    ],
                    "summary": {},
                },
            }
        )

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        generation_id = document.pipeline_generation_id
        await session.commit()

    await StatementExtractionService(
        session_factory,
        settings=get_settings(),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=generation_id,
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        stored = await StatementIndexQueries(session).list_by_document(
            document_id=document_id
        )
        assert [
            (statement.statement_index, statement.statement_text, statement.references)
            for statement in stored
        ] == [
            (0, "Statement text.", [0]),
            (1, "Unresolved reference statement.", []),
        ]
