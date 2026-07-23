from __future__ import annotations

import hashlib
import json

from sqlalchemy import select

from app.ingestion.statements import StatementExtractionService
from app.statement_index.models import DocumentStatement
from app.statement_index.service import StatementIndexService
from doc_processing.extraction.contracts import StatementPipelineConfig
from tests.app.statement_pipeline_fakes import build_statement_pipeline_result
from tests.ocr_fixtures import canonical_ocr_payload


def _canonical_json_sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


async def test_statement_extraction_projects_unresolved_reference_losses(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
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
                            "statement": "Statement text.",
                            "references": [{"raw": "Theorem 1", "resolved_index": 0}],
                        },
                        {
                            "index": 1,
                            "type": "Lemma",
                            "author_label": "2",
                            "statement": "Unresolved reference statement.",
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

    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    expected_resolved_payload = {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "statement": "Statement text.",
                "references": [0],
            },
            {
                "index": 1,
                "type": "Lemma",
                "author_label": "2",
                "statement": "Unresolved reference statement.",
                "references": [],
            },
        ]
    }
    expected_hash = _canonical_json_sha256(expected_resolved_payload)

    async with session_factory() as session:
        stored = await StatementIndexService(session).list_by_document(
            document_id=document_id
        )
        assert [
            (statement.statement_index, statement.statement_text, statement.references)
            for statement in stored
        ] == [
            (0, "Statement text.", [0]),
            (1, "Unresolved reference statement.", []),
        ]

        statement_hashes = (
            await session.scalars(
                select(DocumentStatement.source_resolved_statements_sha256)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index)
            )
        ).all()
        assert statement_hashes == [expected_hash, expected_hash]
