#!/usr/bin/env python3
"""Source-archive helpers for the research statement-extraction layout.

The extractor treats Kaggle/arXiv source submissions as either tarballs or a
single gzipped payload named with a ``_source.tar.gz`` suffix. Decompressed
single-file payloads are written as TeX inputs for later filtering.
"""

from __future__ import annotations

from pathlib import Path

from doc_processing.tex_source import materialize_source_archive


def get_paper_directory(paper_id: str, data_dir: Path) -> Path | None:
    for bucket_dir in data_dir.iterdir():
        if bucket_dir.is_dir():
            paper_dir = bucket_dir / paper_id
            if paper_dir.exists():
                return paper_dir
    return None


def extract_source(paper_dir: Path, paper_id: str) -> Path | None:
    """Adapt the historical paper layout to bounded source materialization."""
    source_file = paper_dir / f"{paper_id}_source.tar.gz"
    source_dir = paper_dir / f"{paper_id}_source"

    if not source_file.exists():
        print(f"  No source file found: {source_file}")
        return None

    if source_dir.exists() and any(source_dir.iterdir()):
        return source_dir

    result = materialize_source_archive(source_file, source_dir)
    if result.available:
        print(f"  Materialized {result.format}: {source_file.name}")
        return result.source_root
    diagnostic = result.diagnostics[0].message if result.diagnostics else result.format
    print(f"  Source unavailable: {diagnostic}")
    return None
