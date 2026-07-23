from __future__ import annotations

import io
from pathlib import Path
import tarfile

from doc_processing.research_pipeline.s02_tex_extract.source_archive_utils import (
    extract_source,
)


def _write_historical_source_archive(
    paper_dir: Path,
    paper_id: str,
    *,
    main_tex: bytes,
) -> None:
    paper_dir.mkdir(parents=True)
    archive_path = paper_dir / f"{paper_id}_source.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        member = tarfile.TarInfo("main.tex")
        member.size = len(main_tex)
        archive.addfile(member, io.BytesIO(main_tex))


def test_extract_source_materializes_and_reuses_historical_archive(
    tmp_path: Path,
) -> None:
    paper_id = "2012.40012"
    paper_dir = tmp_path / paper_id
    original = rb"\documentclass{article}\begin{document}source\end{document}"
    _write_historical_source_archive(paper_dir, paper_id, main_tex=original)

    source_root = extract_source(paper_dir, paper_id)

    expected_root = paper_dir / f"{paper_id}_source"
    assert source_root == expected_root
    assert source_root.is_dir()
    assert source_root.is_relative_to(paper_dir)
    assert (source_root / "main.tex").read_bytes() == original

    retained = b"existing materialization must be reused"
    (source_root / "main.tex").write_bytes(retained)

    assert extract_source(paper_dir, paper_id) == expected_root
    assert (expected_root / "main.tex").read_bytes() == retained


def test_extract_source_returns_none_when_historical_archive_is_missing(
    tmp_path: Path,
) -> None:
    paper_dir = tmp_path / "2012.40012"
    paper_dir.mkdir()

    assert extract_source(paper_dir, "2012.40012") is None


def test_extract_source_returns_none_for_pdf_only_historical_archive(
    tmp_path: Path,
) -> None:
    paper_id = "2012.40012"
    paper_dir = tmp_path / paper_id
    paper_dir.mkdir()
    (paper_dir / f"{paper_id}_source.tar.gz").write_bytes(b"%PDF-1.7 source-only")

    assert extract_source(paper_dir, paper_id) is None
    assert not (paper_dir / f"{paper_id}_source").exists()
