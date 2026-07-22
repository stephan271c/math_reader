#!/usr/bin/env python3
"""Historical corpus layout and source-archive adapters.

The extractor treats Kaggle/arXiv source submissions as either tarballs or a
single gzipped payload named with a ``_source.tar.gz`` suffix. Decompressed
single-file payloads are written as TeX inputs for later filtering. Canonical
AUX compilation lives in :mod:`doc_processing.tex_source`.
"""

from __future__ import annotations

import gzip
from pathlib import Path

from doc_processing.tex_source import materialize_source_archive


def detect_file_type(file_path: Path) -> str:
    """Detect the actual type of a file by reading its magic bytes."""
    with open(file_path, "rb") as f:
        header = f.read(16)

    if header.startswith(b"%PDF"):
        return "pdf"

    if header[:2] == b"\x1f\x8b":
        try:
            with gzip.open(file_path, "rb") as gz:
                inner_header = gz.read(512)
                if len(inner_header) >= 262 and inner_header[257:262] == b"ustar":
                    return "tar.gz"
                if (
                    b"\\document" in inner_header
                    or b"\\begin" in inner_header
                    or b"\\section" in inner_header
                ):
                    return "gzipped_tex"
                return "gzipped_file"
        except Exception:
            return "unknown"

    return "unknown"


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
