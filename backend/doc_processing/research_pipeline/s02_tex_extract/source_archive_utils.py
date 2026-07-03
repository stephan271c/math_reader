#!/usr/bin/env python3
"""Source-archive and aux-compilation helpers for statement extraction.

The extractor treats Kaggle/arXiv source submissions as either tarballs or a
single gzipped payload named with a ``_source.tar.gz`` suffix. Decompressed
single-file payloads are written as TeX inputs for later filtering. Auxiliary
compilation is best effort metadata recovery only; statement extraction must be
able to proceed without compiled labels or bibliography markers.
"""

from __future__ import annotations

import gzip
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)

NEWLABEL_RE = re.compile(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}")
BIBCITE_RE = re.compile(r"\\bibcite\{([^}]*)\}\{([^}]*)\}")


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
    """Materialize a source directory for the paper when TeX source is available."""
    source_file = paper_dir / f"{paper_id}_source.tar.gz"
    source_dir = paper_dir / f"{paper_id}_source"

    if not source_file.exists():
        print(f"  No source file found: {source_file}")
        return None

    if source_dir.exists() and any(source_dir.iterdir()):
        return source_dir

    file_type = detect_file_type(source_file)

    source_dir.mkdir(exist_ok=True)

    if file_type == "pdf":
        print(f"  Skipping PDF-only submission: {source_file.name}")
        source_dir.rmdir()
        return None

    if file_type == "tar.gz":
        try:
            with tarfile.open(source_file, "r:gz") as tar:
                tar.extractall(source_dir, filter="data")
            print(f"  Extracted tar.gz: {source_file.name}")
        except tarfile.TarError as exc:
            print(f"  Error extracting tar.gz {source_file}: {exc}")
            return None
        return source_dir

    if file_type in ("gzipped_tex", "gzipped_file"):
        try:
            with gzip.open(source_file, "rb") as gz:
                content = gz.read()
            output_name = f"{paper_id}.tex"
            output_path = source_dir / output_name
            output_path.write_bytes(content)
            print(f"  Decompressed gzipped file: {source_file.name} -> {output_name}")
        except Exception as exc:
            print(f"  Error decompressing {source_file}: {exc}")
            return None
        return source_dir

    print(f"  Unknown source format: {source_file.name} (type: {file_type})")
    source_dir.rmdir()
    return None


def _parse_aux_files(work_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Read compiled label and citation markers from aux files without repair."""
    label_to_number: dict[str, str] = {}
    bib_key_to_marker: dict[str, str] = {}

    for aux_file in work_dir.rglob("*.aux"):
        try:
            text = aux_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for match in NEWLABEL_RE.finditer(text):
            label = normalize_reference_label_canonical(match.group(1))
            number = normalize_reference_label_canonical(match.group(2))
            if label and number and label not in label_to_number:
                label_to_number[label] = number

        for match in BIBCITE_RE.finditer(text):
            key = match.group(1).strip()
            marker = match.group(2).strip()
            if key and marker and key not in bib_key_to_marker:
                bib_key_to_marker[key] = marker

    return label_to_number, bib_key_to_marker


def _find_compile_targets(tex_files: list[Path]) -> list[Path]:
    ranked: list[tuple[int, Path]] = []
    for tex_file in tex_files:
        try:
            text = tex_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        has_documentclass = bool(re.search(r"\\documentclass", text))
        score = 0
        if has_documentclass:
            score += 10
        if tex_file.name.lower() in {"main.tex", "paper.tex"}:
            score += 5
        ranked.append((score, tex_file))

    ranked.sort(key=lambda item: (-item[0], len(item[1].parts), str(item[1])))
    return [item[1] for item in ranked]


def compile_aux_mappings(
    source_dir: Path,
    tex_files: list[Path],
) -> tuple[dict[str, str], dict[str, str], bool, dict[str, Any]]:
    """Best-effort aux extraction in /tmp; never fails the pipeline."""
    compile_info: dict[str, Any] = {
        "available": False,
        "engine": None,
        "attempts": 0,
        "had_errors": False,
    }
    if not tex_files:
        return {}, {}, False, compile_info

    compile_targets = _find_compile_targets(tex_files)
    if not compile_targets:
        return {}, {}, False, compile_info

    tmp_root = Path(tempfile.mkdtemp(prefix="extract_aux_", dir="/tmp"))
    work_dir = tmp_root / "source"
    shutil.copytree(source_dir, work_dir)

    engines = ("pdflatex", "lualatex")
    try:
        for target in compile_targets[:3]:
            # Source trees often contain examples, response letters, or generated
            # fragments; trying only likely roots keeps aux recovery bounded.
            rel_target = target.relative_to(source_dir)
            target_in_tmp = work_dir / rel_target
            if not target_in_tmp.exists():
                continue
            for engine in engines:
                compile_info["attempts"] = int(compile_info["attempts"]) + 1
                try:
                    run = subprocess.run(
                        [
                            engine,
                            "-interaction=nonstopmode",
                            "-file-line-error",
                            "-draftmode",
                            str(target_in_tmp.name),
                        ],
                        cwd=target_in_tmp.parent,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=45,
                        check=False,
                    )
                    if run.returncode != 0:
                        compile_info["had_errors"] = True
                except (OSError, subprocess.TimeoutExpired):
                    compile_info["had_errors"] = True
                    continue

                labels, bib_map = _parse_aux_files(work_dir)
                if labels or bib_map:
                    compile_info["available"] = True
                    compile_info["engine"] = engine
                    return labels, bib_map, True, compile_info

        labels, bib_map = _parse_aux_files(work_dir)
        compile_info["available"] = bool(labels or bib_map)
        return labels, bib_map, bool(compile_info["available"]), compile_info
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
