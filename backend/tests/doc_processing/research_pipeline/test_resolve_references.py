from doc_processing.research_pipeline.s05_postprocess.resolve_statement_references import (
    resolve_directory,
)
from tests.doc_processing.research_pipeline.artifact_builders import (
    PaperArtifactBuilder,
)


def test_bare_simple_equation_is_promoted_only_by_exact_registry_corroboration(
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
                "equations": [r"\tag{4}"],
                "references": [],
            },
            {
                "type": "Proposition",
                "author_label": "2",
                "system_number": "2",
                "equations": [],
                "references": [{"raw": "(4)", "kind": "absolute", "target": None}],
            },
        ],
    )

    result = resolve_directory(input_dir, link_equation_bboxes=False)
    reference = result["statements"][1]["references"][0]

    assert reference["equation_reference"] is True
    assert reference["resolved_index"] == 0
    assert "equation_locators" not in reference
    assert reference["equation_link"]["equation_labels"] == ["4"]


def test_bare_simple_parenthetical_without_corroboration_stays_non_equation(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Proposition",
                "author_label": "1",
                "system_number": "1",
                "equations": [],
                "references": [{"raw": "(4)", "kind": "absolute", "target": None}],
            }
        ],
    )

    result = resolve_directory(input_dir, link_equation_bboxes=False)
    reference = result["statements"][0]["references"][0]

    assert reference.get("equation_reference") is not True
    assert "equation_link" not in reference


def test_bare_simple_equation_is_promoted_by_formula_bbox_corroboration(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paper-simple",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1000, 100],
                    "polygon": [],
                    "content": "Source theorem",
                },
                {
                    "index": 1,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 200, 1000, 300],
                    "polygon": [],
                    "content": "x = y \\quad (4)",
                },
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paper-simple_part_001.json",
        [
            {
                "type": "Proposition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Source theorem",
                "equations": [],
                "references": [{"raw": "(4)", "kind": "absolute", "target": None}],
            }
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    reference = result["statements"][0]["references"][0]

    assert reference["equation_reference"] is True
    assert reference["equation_link"]["status"] == "linked_bbox_only"
    assert (
        reference["equation_link"]["geometry_resolution"]["exactness"] == "exact_bbox"
    )


def test_bare_parenthetical_in_mathy_text_does_not_promote_prose_condition(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paper-text-condition",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1000, 100],
                    "polygon": [],
                    "content": "Assume x = y under the prose condition (A1).",
                }
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paper-text-condition_part_001.json",
        [
            {
                "type": "Proposition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Assume x = y under the prose condition (A1).",
                "equations": [],
                "references": [{"raw": "(A1)", "kind": "absolute", "target": None}],
            }
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    reference = result["statements"][0]["references"][0]

    assert reference.get("equation_reference") is not True
    assert "equation_link" not in reference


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
    assert ref["resolution_method"] == "exact_unique_author_label"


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
    assert ref["resolution_method"] == "exact_unique_author_label"
    assert "resolution_confidence" not in ref
    assert len(used_by) == 1
    assert used_by[0]["statement_index"] == 1
    assert used_by[0]["references"] == [
        {
            "raw": "Lemma 1",
            "kind": "absolute",
            "resolved_type": "Lemma",
            "resolution_method": "exact_unique_author_label",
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
    assert match["source"] == "global_unique_bbox_tag"
