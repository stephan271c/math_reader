from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from doc_processing.tex_source import (
    TEX_EXTRACTION_SCHEMA_VERSION,
    TexCompilationArtifacts,
    TexExtractionResult,
)


@dataclass
class FakeAuxCompiler:
    result: TexCompilationArtifacts
    received: Path | None = None
    calls: list[Path] = field(default_factory=list)

    def __call__(self, source_root: Path) -> TexCompilationArtifacts:
        self.received = source_root
        self.calls.append(self.received)
        return self.result


def _tex_result(**overrides: object) -> TexExtractionResult:
    values: dict[str, object] = {
        "schema_version": TEX_EXTRACTION_SCHEMA_VERSION,
        "status": "available",
        "selected_root": "main.tex",
        "reachable_files": ("main.tex",),
        "alternative_roots": (),
        "source_tree_hash": "source-hash",
        "statements": (),
        "proof_candidates": (),
        "reference_mentions": (),
        "reference_targets": (),
        "compilation": TexCompilationArtifacts(),
        "diagnostics": (),
    }
    values.update(overrides)
    return TexExtractionResult(**values)  # type: ignore[arg-type]


__all__ = (
    "FakeAuxCompiler",
    "_tex_result",
)
