import asyncio
import json
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.session import get_session_factory
from app.documents.models import Document
from app.documents.repositories.artifacts import require_pdf_line_index_artifact

from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.selection.alignment import iter_alignment_page_shards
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

        print("Building alignment page shards... This might take a moment.")
        pdf_line_index = require_pdf_line_index_artifact(
            artifact,
            document_id=doc.id,
        )
        shards = list(
            iter_alignment_page_shards(
                document_id=str(doc.id),
                source=AlignmentSourceSnapshot(
                    content=CanonicalOcrContent.from_persisted(
                        markdown=artifact.ocr_markdown,
                        blocks=artifact.ocr_blocks_json,
                    ),
                    source_pdf=artifact.source_pdf,
                    source_pdf_sha256=artifact.source_pdf_sha256,
                ),
                pdf_line_index=pdf_line_index,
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
