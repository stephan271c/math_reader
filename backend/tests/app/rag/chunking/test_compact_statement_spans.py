from __future__ import annotations

from app.rag.chunking.rag_chunking import build_rag_chunks
from app.statement_index.schemas import RAGStatementSourceRecord
from tests.app.rag.chunking.rag_chunking_scenarios import build_layout_context


def test_every_published_statement_and_proof_span_is_atomic() -> None:
    statement = "Published theorem text differs from its display copy."
    proof = "Delayed proof is independently atomic."
    markdown = f"{statement}\n\nintervening discussion\n\n{proof}"
    proof_start = markdown.index(proof)
    record = RAGStatementSourceRecord(
        statement_index=4,
        statement_type="Theorem",
        author_label="4",
        system_number="4",
        statement_text="Theorem 4. Clean product text.",
        markdown_start_offset=0,
        markdown_end_offset=len(statement),
        proof_markdown_start_offset=proof_start,
        proof_markdown_end_offset=proof_start + len(proof),
    )

    chunks = build_rag_chunks(
        markdown,
        [record],
        layout_context=build_layout_context(markdown),
        max_chars=24,
        min_chunk_chars=0,
    )

    owner_chunks = [
        chunk
        for chunk in chunks
        if any(
            membership["statement_index"] == 4
            for membership in chunk["statement_part_memberships"]
        )
    ]
    assert len(owner_chunks) == 2
    assert [item["statement_part_memberships"] for item in owner_chunks] == [
        [{"statement_index": 4, "parts": ["statement"]}],
        [{"statement_index": 4, "parts": ["proof"]}],
    ]
