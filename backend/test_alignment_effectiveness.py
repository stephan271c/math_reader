import asyncio
import json
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.session import get_session_factory
from app.documents.models import Document
from doc_processing.layout.bbox_index import parse_glm_ocr_blocks_payload
from doc_processing.selection.alignment import iter_selection_alignment_page_shards
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot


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

        print("Building selection alignment page shards... This might take a moment.")
        ocr_blocks = parse_glm_ocr_blocks_payload(artifact.ocr_blocks_json)
        shards = list(
            iter_selection_alignment_page_shards(
                document_id=str(doc.id),
                source=AlignmentSourceSnapshot(
                    markdown_text=artifact.ocr_markdown,
                    ocr_blocks=ocr_blocks,
                    source_pdf=artifact.source_pdf,
                ),
            )
        )
        lines = [
            line
            for shard in shards
            for line in shard.alignment_json.get("lines", [])
            if isinstance(line, dict)
        ]

        summary = {
            "page_shard_count": len(shards),
            "line_count": sum(
                int(shard.alignment_json.get("build_summary", {}).get("line_count", 0))
                for shard in shards
            ),
            "mapped_line_count": sum(
                int(
                    shard.alignment_json.get("build_summary", {}).get(
                        "mapped_line_count", 0
                    )
                )
                for shard in shards
            ),
        }
        print("\n--- Build Summary ---")
        print(json.dumps(summary, indent=2))

        print(
            f"\nCoverage: {summary['mapped_line_count']} / {summary['line_count']} lines mapped ({(summary['mapped_line_count'] / max(1, summary['line_count'])) * 100:.1f}%)"
        )

        print("\n--- Sample Line Mappings ---")
        mapped_lines = [line for line in lines if line.get("markdown_fragments")]
        if mapped_lines:
            print("\n[Example Mapped Line]")
            sample = mapped_lines[min(10, len(mapped_lines) - 1)]
            print(f"PDF Text: {sample.get('text', '')}")
            print(f"Match Modes: {sample.get('match_modes', [])}")
            print(f"Fragments Mapped: {len(sample.get('markdown_fragments', []))}")

        unmapped_lines = [line for line in lines if not line.get("markdown_fragments")]
        if unmapped_lines:
            print("\n[Example Unmapped Line]")
            sample = unmapped_lines[0]
            print(f"PDF Text: {sample.get('text', '')}")
            print("Fragments Mapped: 0")


if __name__ == "__main__":
    asyncio.run(main())
