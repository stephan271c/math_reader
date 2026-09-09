from __future__ import annotations

import json
from pathlib import Path

from doc_processing.research_pipeline.s05_postprocess.reference_files import (
    load_bbox_index,
)
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload


def _write_processed_bbox_fixture(
    tmp_path: Path,
    payload: object,
) -> tuple[Path, Path]:
    paper_dir = tmp_path / "paper-1"
    split_dir = paper_dir / "split"
    split_dir.mkdir(parents=True)
    source_file = split_dir / "paper-1_part_001.json"
    source_file.write_text("{}", encoding="utf-8")
    bbox_file = paper_dir / "paper-1.json"
    bbox_file.write_text(json.dumps(payload), encoding="utf-8")
    return source_file, bbox_file


def test_load_bbox_index_accepts_canonical_processed_artifact_file(
    tmp_path: Path,
) -> None:
    payload = [
        [
            canonical_ocr_block("Theorem 1. Let x = y."),
            canonical_ocr_block(
                r"\tag{2.1} x = y",
                index=1,
                label="formula",
                native_label="equation",
                bbox_2d=[0, 100, 100, 200],
                polygon=[[0, 100], [100, 100], [100, 200], [0, 200]],
            ),
        ]
    ]
    source_file, bbox_file = _write_processed_bbox_fixture(tmp_path, payload)

    index = load_bbox_index([str(source_file)])

    assert index is not None
    assert index["paper_id"] == "paper-1"
    assert index["bbox_file"] == str(bbox_file)
    assert index["tag_to_blocks"] == {"2.1": [1]}


def test_load_bbox_index_resolves_relative_source_against_explicit_base(
    tmp_path: Path,
) -> None:
    payload = [[canonical_ocr_block(r"\tag{2.1} x = y")]]
    source_file, bbox_file = _write_processed_bbox_fixture(tmp_path, payload)

    index = load_bbox_index(
        [str(source_file.relative_to(tmp_path))],
        base_path=tmp_path,
    )

    assert index is not None
    assert Path(index["bbox_file"]).resolve() == bbox_file


def test_load_bbox_index_rejects_legacy_and_malformed_artifacts(
    tmp_path: Path,
) -> None:
    for case_index, payload in enumerate(
        (
            {"pages": canonical_ocr_payload("wrapped OCR")},
            [[{"content": "missing required GLM-OCR block fields"}]],
        )
    ):
        case_root = tmp_path / str(case_index)
        source_file, _bbox_file = _write_processed_bbox_fixture(case_root, payload)
        assert load_bbox_index([str(source_file)]) is None
