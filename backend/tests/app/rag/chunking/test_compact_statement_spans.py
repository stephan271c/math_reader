from __future__ import annotations

from app.rag.chunking.rag_chunking import build_rag_chunks
from app.statement_index.schemas import RAGStatementSourceRecord
from doc_processing.retrieval.search_normalization import normalize_search_text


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


def test_semantic_statement_text_does_not_replace_ocr_chunk_or_search_text() -> None:
    ocr_statement = r"Theorem 7. Let $x^{\prime}$ be fixed."
    semantic_statement = r"Theorem 7. Let $x^\prime$ be fixed."
    record = RAGStatementSourceRecord(
        statement_index=7,
        statement_type="Theorem",
        author_label="7",
        system_number="7",
        statement_text=semantic_statement,
        markdown_start_offset=0,
        markdown_end_offset=len(ocr_statement),
        proof_markdown_start_offset=None,
        proof_markdown_end_offset=None,
    )

    chunks = build_rag_chunks(
        ocr_statement,
        [record],
        max_chars=20,
        min_chunk_chars=0,
    )

    assert len(chunks) == 1
    assert chunks[0]["text"] == ocr_statement
    assert chunks[0]["search_text"] == normalize_search_text(ocr_statement)
    assert semantic_statement not in chunks[0].values()
    assert chunks[0]["statement_part_memberships"] == [
        {"statement_index": 7, "parts": ["statement"]}
    ]
