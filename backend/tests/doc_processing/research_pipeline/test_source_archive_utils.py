from __future__ import annotations

import gzip
from pathlib import Path

from doc_processing.research_pipeline.s02_tex_extract.source_archive_utils import (
    extract_source,
)


def test_extract_source_materializes_historical_single_file_archive(
    tmp_path: Path,
) -> None:
    paper_id = "2012.40013v2"
    paper_dir = tmp_path / paper_id
    paper_dir.mkdir()
    source_archive = paper_dir / f"{paper_id}_source.tar.gz"
    source_text = rb"\documentclass{article}\begin{document}x\end{document}"
    with gzip.open(source_archive, "wb") as output:
        output.write(source_text)

    source_root = extract_source(paper_dir, paper_id)

    assert source_root == paper_dir / f"{paper_id}_source"
    assert source_root is not None
    assert (source_root / f"{paper_id}_source.tex").read_bytes() == source_text
