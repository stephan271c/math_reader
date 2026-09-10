from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast
from uuid import UUID

import pytest

import scripts.maintenance.recover_legacy_document as recovery_module
from app.ingestion.ocr_providers.contracts import OcrParseResult
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import NormalizedExtractionPayload
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from scripts.maintenance.recover_legacy_document import (
    LegacyDocument,
    LegacyExtractionPart,
    _json_document,
    _load_bound_replay_payload,
    _publishable_statements,
    _select_replay_location_ranges,
    load_recovery_projection,
    normalize_legacy_document,
)
from doc_processing.layout.artifacts.ocr_normalization import (
    OCR_NORMALIZATION_REVISION,
    normalize_canonical_ocr_content_with_projection,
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
    prefix = "Prefix $x _ "
    mixed_formula = "{ 1 }"
    suffix = "$ keeps prose."
    first = prefix + mixed_formula + suffix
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
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(mixed_formula, label="formula"),
                    canonical_ocr_block(suffix),
                ],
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
        r"Prefix $x_{1}$ keeps prose."
        "\n\n"
        r"\mathrm{Hom} ( A , B )"
    )
    assert tuple(
        block["content"] for block in normalized.ocr_content.copy_blocks()[0]
    ) == ("Prefix $x_", "{1}", "$ keeps prose.")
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


def test_recovery_reuses_canonical_ocr_normalization_result() -> None:
    assert (
        recovery_module.normalize_canonical_ocr_content_with_projection
        is normalize_canonical_ocr_content_with_projection
    )


def test_admission_and_recovery_share_exact_repeated_character_projection() -> None:
    source = ("x^ ", " 2")
    payload = cast(
        NormalizedExtractionPayload,
        {"model": "saved-model", "response": []},
    )
    legacy = LegacyDocument(
        document_id=UUID("00000000-0000-0000-0000-000000000031"),
        title="Repeated boundary",
        original_filename="repeated.pdf",
        source_pdf=b"repeated-pdf",
        ocr_content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0], label="formula"),
                    canonical_ocr_block(source[1]),
                ]
            ],
        ),
        extraction_parts=(LegacyExtractionPart("part", 0, 5, payload),),
        tex_source_archive=None,
        tex_source_sha256=None,
    )

    admitted = OcrParseResult(content=legacy.ocr_content).content
    recovered = normalize_legacy_document(legacy)

    assert recovered.ocr_content.markdown == admitted.markdown == "x^2"
    assert recovered.ocr_content.copy_blocks() == admitted.copy_blocks()
    assert tuple(block["content"] for block in admitted.copy_blocks()[0]) == ("x^", "2")
    assert recovered.extraction_parts[0].source_end == len(admitted.markdown)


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
