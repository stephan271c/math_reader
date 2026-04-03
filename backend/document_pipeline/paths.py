from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from backend.llm_io.model_paths import sanitize_model_name


@dataclass(frozen=True)
class DocumentWorkspace:
    root: Path
    document_id: str

    def ensure_dirs(self) -> None:
        for path in (
            self.input_dir,
            self.ocr_dir,
            self.chunks_dir,
            self.manifest_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    @property
    def input_pdf_path(self) -> Path:
        return self.input_dir / "source.pdf"

    @property
    def ocr_dir(self) -> Path:
        return self.root / "ocr"

    @property
    def ocr_markdown_path(self) -> Path:
        return self.ocr_dir / "document.md"

    @property
    def ocr_blocks_path(self) -> Path:
        return self.ocr_dir / "blocks.json"

    @property
    def chunks_dir(self) -> Path:
        return self.root / "chunks"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def llm_dir(self, model: str) -> Path:
        return self.root / "llm" / sanitize_model_name(model)

    def llm_raw_dir(self, model: str) -> Path:
        return self.llm_dir(model) / "raw"

    def llm_normalized_dir(self, model: str) -> Path:
        return self.llm_dir(model) / "normalized"

    def enriched_dir(self, model: str) -> Path:
        return self.root / "enriched" / sanitize_model_name(model)

    def enriched_resolved_path(self, model: str) -> Path:
        return self.enriched_dir(model) / "resolved_statements.json"

    def enriched_highlights_path(self, model: str) -> Path:
        return self.enriched_dir(model) / "highlight_regions.json"

    def rag_dir(self, model: str) -> Path:
        return self.root / "rag" / sanitize_model_name(model)

    def rag_chunks_dir(self, model: str) -> Path:
        return self.rag_dir(model) / "chunks"

    def rag_manifest_path(self, model: str) -> Path:
        return self.rag_dir(model) / "chunks.json"
