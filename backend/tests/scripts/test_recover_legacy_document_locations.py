from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast
from uuid import UUID

import pytest

from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import NormalizedExtractionPayload
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from scripts.recover_legacy_document import (
    LegacyDocument,
    LegacyExtractionPart,
    _deletion_only_offset_projection,
    _json_document,
    _load_bound_replay_payload,
    _publishable_statements,
    _select_replay_location_ranges,
    load_recovery_projection,
    normalize_legacy_document,
)
from doc_processing.layout.artifacts.ocr_normalization import (
    OCR_NORMALIZATION_REVISION,
)
from tests.ocr_fixtures import canonical_ocr_block


def _best_effort_location(*spans: tuple[int, int]) -> dict[str, object]:
    return {
        "schema_version": "statement-location-v1",
        "text_locations": [
            {
                "source_kind": "statement",
                "source_order": source_order,
                "span": {"start_offset": start, "end_offset": end},
                "role": "best_effort",
                "navigation": True,
                "atomic_chunk_protection": True,
            }
            for source_order, (start, end) in enumerate(spans)
        ],
        "geometry_slices": [],
    }


def test_recovery_promotes_one_best_effort_span_and_filters_only_missing_targets() -> (
    None
):
    resolved = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "system_number": "1",
                "statement": "Selected fragment",
                "markdown_start_offset": None,
                "markdown_end_offset": None,
                "statement_location": _best_effort_location((4, 20), (40, 55)),
                "references": [1],
            },
            {
                "index": 1,
                "type": "Theorem",
                "system_number": "2",
                "statement": "Unsupported row",
                "markdown_start_offset": None,
                "markdown_end_offset": None,
                "references": [0],
            },
        ]
    }

    selected = _select_replay_location_ranges(resolved)
    rows = selected["statements"]
    assert rows[0]["markdown_start_offset"] == 4
    assert rows[0]["markdown_end_offset"] == 20
    assert rows[1]["markdown_start_offset"] is None

    publishable, unlocated_count, _omitted_proofs = _publishable_statements(
        AppResolvedStatements.from_pipeline_payload(selected)
    )
    [published] = publishable.as_dict()["statements"]
    assert published["index"] == 0
    assert published["references"] == []
    assert "statement_location" not in published
    assert unlocated_count == 1


def _legacy_with_spaced_math() -> LegacyDocument:
    first = r"Prefix $\mathbb { C }$ keeps prose."
    second = r"\mathrm { Hom } ( A , B )"
    separator = "\n\n"
    markdown = first + separator + second
    boundary = len(first + separator)
    payload = cast(
        NormalizedExtractionPayload,
        {"model": "saved-model", "response": []},
    )
    return LegacyDocument(
        document_id=UUID("00000000-0000-0000-0000-000000000029"),
        title="Retained source",
        original_filename="retained.pdf",
        source_pdf=b"retained-pdf",
        ocr_content=CanonicalOcrContent(
            markdown=markdown,
            blocks=[
                [canonical_ocr_block(first)],
                [canonical_ocr_block(second, label="formula")],
            ],
        ),
        extraction_parts=(
            LegacyExtractionPart("part-1", 0, boundary, payload),
            LegacyExtractionPart("part-2", boundary, len(markdown), payload),
        ),
        tex_source_archive=None,
        tex_source_sha256=None,
    )


def test_recovery_normalizes_ocr_and_rebases_saved_parts_without_gaps() -> None:
    legacy = _legacy_with_spaced_math()

    normalized = normalize_legacy_document(legacy)

    assert normalized.ocr_content.markdown == (
        r"Prefix $\mathbb{C}$ keeps prose."
        "\n\n"
        r"\mathrm{Hom} ( A , B )"
    )
    assert normalized.ocr_content.copy_blocks()[1][0]["content"] == (
        r"\mathrm{Hom} ( A , B )"
    )
    first, second = normalized.extraction_parts
    assert (first.source_start, first.source_end) == (0, second.source_start)
    assert second.source_end == len(normalized.ocr_content.markdown)
    assert first.payload is legacy.extraction_parts[0].payload
    assert second.payload is legacy.extraction_parts[1].payload
    assert (
        normalized.ocr_content.markdown[first.source_start : first.source_end]
        + normalized.ocr_content.markdown[second.source_start : second.source_end]
        == normalized.ocr_content.markdown
    )


def test_recovery_offset_projection_maps_boundaries_around_deleted_spaces() -> None:
    source = r"$\mathbb { C }$"
    normalized = r"$\mathbb{C}$"

    projection = _deletion_only_offset_projection(source, normalized)

    assert projection[0] == 0
    assert projection[-1] == len(normalized)
    assert list(projection) == sorted(projection)
    # Every boundary inside the removed run maps to the same normalized boundary.
    command_end = source.index("{")
    assert projection[command_end - 1] == projection[command_end]
    inner_close = source.index("}", command_end)
    assert projection[inner_close - 1] == projection[inner_close]


def test_recovery_offset_projection_rejects_non_deletion_changes() -> None:
    with pytest.raises(ValueError, match="only delete"):
        _deletion_only_offset_projection("abc", "adc")


async def test_recovery_rejects_replay_without_normalized_source_manifest(
    tmp_path,
) -> None:
    replay_file = tmp_path / "pipeline-replay.json"
    replay_file.write_text(json.dumps({"resolved_statements": {"statements": []}}))

    with pytest.raises(ValueError, match="normalization-bound manifest"):
        await load_recovery_projection(
            normalize_legacy_document(_legacy_with_spaced_math()),
            replay_file,
        )


def _write_bound_replay(
    tmp_path: Path,
    legacy: LegacyDocument,
) -> tuple[Path, dict[str, object]]:
    payload = {"resolved_statements": {"statements": []}}
    replay_document = _json_document(payload)
    replay_file = tmp_path / "pipeline-replay.json"
    replay_file.write_text(replay_document, encoding="utf-8")
    manifest = {
        "document_id": str(legacy.document_id),
        "source_pdf_sha256": sha256(legacy.source_pdf).hexdigest(),
        "ocr_normalization_revision": OCR_NORMALIZATION_REVISION,
        "ocr_markdown_sha256": sha256(
            legacy.ocr_content.markdown.encode("utf-8")
        ).hexdigest(),
        "legacy_tex_source_sha256": legacy.tex_source_sha256,
        "pipeline_replay_sha256": sha256(replay_document.encode("utf-8")).hexdigest(),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return replay_file, payload


def test_recovery_replay_is_bound_to_exact_bytes_and_source_identity(tmp_path) -> None:
    legacy = normalize_legacy_document(_legacy_with_spaced_math())
    replay_file, payload = _write_bound_replay(tmp_path, legacy)

    assert _load_bound_replay_payload(legacy, replay_file) == payload

    replay_file.write_text('{"resolved_statements":{"statements":[{}]}}')
    with pytest.raises(ValueError, match="source manifest"):
        _load_bound_replay_payload(legacy, replay_file)


def test_recovery_replay_rejects_a_swapped_document(tmp_path) -> None:
    legacy = normalize_legacy_document(_legacy_with_spaced_math())
    replay_file, _payload = _write_bound_replay(tmp_path, legacy)
    swapped = replace(
        legacy,
        document_id=UUID("00000000-0000-0000-0000-000000000030"),
    )

    with pytest.raises(ValueError, match="source manifest"):
        _load_bound_replay_payload(swapped, replay_file)
