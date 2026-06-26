from doc_processing.research_pipeline.s05_postprocess.resolve_statement_references import (
    resolve_directory,
)
from tests.doc_processing.research_pipeline.artifact_builders import (
    PaperArtifactBuilder,
)


def test_flatten_and_indexing_across_parts(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": "1",
                "system_number": "1",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "references": [],
            },
        ],
    )
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_002.json",
        [
            {
                "type": "Lemma",
                "author_label": "3",
                "system_number": "3",
                "references": [],
            }
        ],
    )

    result = resolve_directory(input_dir)
    statements = result["statements"]

    assert [s["index"] for s in statements] == [0, 1, 2]
    for statement in statements:
        assert "part_file" not in statement
        assert "part_statement_index" not in statement


def test_basic_absolute_resolution_with_target_across_parts(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Proposition",
                "author_label": "13",
                "system_number": "13",
                "references": [],
            }
        ],
    )
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_002.json",
        [
            {
                "type": "Theorem",
                "author_label": "20",
                "system_number": "20",
                "references": [
                    {
                        "raw": "Proposition 13",
                        "kind": "absolute",
                        "target": "13",
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    assert ref["resolved_index"] == 0
    assert ref["resolved_type"] == "Proposition"
    assert ref["resolution_method"] == "absolute_target_registry"


def test_resolved_internal_reference_adds_used_by_link(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "references": [{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    used_by = result["statements"][0]["used_by"]

    assert ref["resolved_index"] == 0
    assert ref["resolved_type"] == "Lemma"
    assert ref["resolution_method"] == "absolute_target_registry"
    assert ref["resolution_confidence"] == "high"
    assert len(used_by) == 1
    assert used_by[0]["statement_index"] == 1
    assert used_by[0]["references"] == [
        {
            "raw": "Lemma 1",
            "kind": "absolute",
            "resolved_type": "Lemma",
            "resolution_method": "absolute_target_registry",
            "resolution_confidence": "high",
        }
    ]
    assert result["statements"][1]["used_by"] == []


def test_absolute_bracket_citation_is_tagged(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "references": [{"raw": "[2, 4]", "kind": "absolute", "target": None}],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["citation_reference"]
    assert ref["resolved_index"] is None
    assert ref["analysis_status"] == "citation"


def test_global_bbox_fallback_when_near_misses(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paperg",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "Ref statement for global fallback.",
                },
                {
                    "index": 1,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 1, 1, 2],
                    "polygon": [],
                    "content": "filler",
                },
            ],
            [
                {
                    "index": 0,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "$$ c \\\\tag{4.5} $$",
                }
            ],
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paperg_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Ref statement for global fallback.",
                "equations": [],
                "references": [{"raw": "(4.5)", "kind": "absolute", "target": None}],
            }
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir, bbox_near_window=1)
    match = result["statements"][0]["references"][0]["equation_link"][
        "equation_bbox_matches"
    ][0]
    assert match["source"] == "global_bbox_tag"
