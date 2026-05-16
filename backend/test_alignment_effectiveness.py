import asyncio
import json
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.session import get_session_factory
from app.models.document import Document
from doc_processing.selection.alignment import build_selection_alignment_index

from sqlalchemy.orm import selectinload

async def main():
    async_session_factory = get_session_factory()
    async with async_session_factory() as session:
        # Fetch the most recently OCR'd document
        result = await session.execute(
            select(Document)
            .options(selectinload(Document.artifact))
            .where(Document.status.in_(["ocr_ready", "indexed"]))
            .order_by(Document.created_at.desc())
            .limit(1)
        )
        doc = result.scalar_one_or_none()

        if not doc:
            print("No OCR'd documents found.")
            return

        print(f"Testing alignment for document: {doc.id}")

        artifact = doc.artifact
        if not artifact or not artifact.ocr_markdown or not artifact.ocr_blocks_json:
            print("Document missing required OCR artifacts.")
            return

        print("Building selection alignment index... This might take a moment.")
        alignment_index = build_selection_alignment_index(
            document_id=str(doc.id),
            markdown_text=artifact.ocr_markdown,
            ocr_blocks=artifact.ocr_blocks_json,
            source_pdf=artifact.source_pdf
        )

        summary = alignment_index["build_summary"]
        print("\n--- Build Summary ---")
        print(json.dumps(summary, indent=2))

        print(f"\nCoverage: {summary['mapped_sentence_count']} / {summary['sentence_count']} sentences mapped ({(summary['mapped_sentence_count']/max(1, summary['sentence_count']))*100:.1f}%)")
        print(f"Coverage: {summary['mapped_line_count']} / {summary['line_count']} lines mapped ({(summary['mapped_line_count']/max(1, summary['line_count']))*100:.1f}%)")

        print("\n--- Sample Sentence Mappings ---")
        sentences = alignment_index["sentences"]
        
        # Show a strong match
        mapped_sentences = [s for s in sentences if s["line_regions"]]
        if mapped_sentences:
            print("\n[Example Mapped Sentence]")
            sample = mapped_sentences[min(10, len(mapped_sentences)-1)]
            print(f"Markdown Text: {sample['markdown_text']}")
            print(f"Match Modes: {sample['match_modes']}")
            print(f"Lines Mapped: {len(sample['line_regions'])}")
            
        # Show a weak match or unmapped if any
        unmapped_sentences = [s for s in sentences if not s["line_regions"]]
        if unmapped_sentences:
            print("\n[Example Unmapped Sentence]")
            sample = unmapped_sentences[0]
            print(f"Markdown Text: {sample['markdown_text']}")
            print("Lines Mapped: 0")

        # Show a multi-line match
        multi_line_sentences = [s for s in sentences if len(s["line_regions"]) > 1]
        if multi_line_sentences:
            print("\n[Example Multi-line Mapped Sentence]")
            sample = multi_line_sentences[0]
            print(f"Markdown Text: {sample['markdown_text']}")
            print(f"Match Modes: {sample['match_modes']}")
            print(f"Lines Mapped: {len(sample['line_regions'])}")

if __name__ == "__main__":
    asyncio.run(main())
