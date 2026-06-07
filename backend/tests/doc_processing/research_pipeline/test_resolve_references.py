import pytest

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


def test_bbox_path_derivation_and_equation_link_object(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paperx",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 10, 10],
                    "polygon": [],
                    "content": "Ref statement text alpha beta gamma.",
                },
                {
                    "index": 1,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 11, 10, 20],
                    "polygon": [],
                    "content": "$$ x+y=1 \\\\tag{2.1} $$",
                },
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paperx_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "statement": "Ref statement text alpha beta gamma.",
                "equations": [],
                "references": [{"raw": "(2.1)", "kind": "absolute", "target": None}],
            }
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert "equation_link" in ref
    assert ref["equation_link"]["equation_labels"] == ["2.1"]
    assert result["summary"]["bbox_index_loaded"]


def test_used_by_groups_multiple_references_from_same_source_statement(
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
                "references": [
                    {"raw": "Lemma 1", "kind": "absolute", "target": "1"},
                    {
                        "raw": "the proof of Lemma 1",
                        "kind": "absolute",
                        "target": None,
                    },
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    used_by = result["statements"][0]["used_by"]

    assert len(used_by) == 1
    assert used_by[0]["statement_index"] == 1
    assert [ref["raw"] for ref in used_by[0]["references"]] == [
        "Lemma 1",
        "the proof of Lemma 1",
    ]


def test_unresolved_and_external_citation_references_do_not_add_used_by_links(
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
                "references": [
                    {"raw": "Proposition 9", "kind": "absolute", "target": "9"},
                    {
                        "raw": "[AB16, Thm. 1.6]",
                        "kind": "semantic",
                        "citation": "[AB16]",
                        "target": None,
                        "resolved_index": 0,
                    },
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)

    assert result["statements"][0]["used_by"] == []
    assert result["statements"][1]["used_by"] == []


def test_all_statements_get_empty_used_by_when_no_reverse_links_exist(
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

    result = resolve_directory(input_dir)

    assert [statement["used_by"] for statement in result["statements"]] == [[], []]


def test_target_precedence_over_raw_label(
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
            },
            {
                "type": "Proposition",
                "author_label": "15",
                "system_number": "15",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "99",
                "system_number": "99",
                "references": [
                    {
                        "raw": "Proposition 15",
                        "kind": "absolute",
                        "target": "13",
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][2]["references"][0]
    assert ref["resolved_index"] == 0
    assert ref["resolved_type"] == "Proposition"


def test_raw_fallback_parsing_for_absolute_reference(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "29",
                "system_number": "29",
                "references": [],
            },
            {
                "type": "Corollary",
                "author_label": "30",
                "system_number": "30",
                "references": [
                    {
                        "raw": "The proof of Theorem 29",
                        "kind": "absolute",
                        "target": None,
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    assert ref["resolved_index"] == 0
    assert ref["resolved_type"] == "Theorem"


def test_tie_break_and_distance_selection(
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
            {
                "type": "Proposition",
                "author_label": "3",
                "system_number": "3",
                "references": [{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
            },
            {
                "type": "Corollary",
                "author_label": "4",
                "system_number": "4",
                "references": [{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
            },
            {
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "references": [],
            },
        ],
    )

    result = resolve_directory(input_dir)
    refs = [
        result["statements"][1]["references"][0],
        result["statements"][2]["references"][0],
        result["statements"][3]["references"][0],
    ]
    assert refs[0]["resolved_index"] == 0
    assert refs[1]["resolved_index"] is None
    assert refs[2]["resolved_index"] == 4


def test_out_of_scope_absolute_reference_stays_unresolved(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "10",
                "system_number": "10",
                "references": [
                    {"raw": "Eq. (2.1)", "kind": "absolute", "target": None}
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["resolved_index"] is None
    assert ref["resolved_type"] is None


def test_unresolved_absolute_reference_records_not_found_counter(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "10",
                "system_number": "10",
                "references": [
                    {
                        "raw": "Proposition 9",
                        "kind": "absolute",
                        "target": "9",
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["resolved_index"] is None
    assert ref["resolved_type"] is None
    assert ref["resolution_method"] == "absolute_not_found"
    assert (
        result["summary"]["unresolved_resolution_method_counts"]["absolute_not_found"]
        == 1
    )


def test_absolute_abbreviation_parses_and_resolves(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "1.6",
                "system_number": "1.6",
                "references": [],
            },
            {
                "type": "Remark",
                "author_label": "2",
                "system_number": "2",
                "references": [{"raw": "Thm. 1.6", "kind": "absolute", "target": None}],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    assert ref["resolved_index"] == 0
    assert ref["resolved_type"] == "Theorem"


def test_semantic_citation_records_parsed_type_and_number(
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
                "references": [
                    {
                        "raw": "[AB16, Thm. 1.6]",
                        "kind": "semantic",
                        "citation": "[AB16]",
                        "target": None,
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["citation_statement_type"] == "theorem"
    assert ref["citation_statement_number"] == "1.6"
    assert ref["analysis_status"] == "citation"


def test_semantic_without_citation_is_not_tagged_as_citation_style(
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
                "references": [
                    {
                        "raw": "Thm. 1.6",
                        "kind": "semantic",
                        "citation": None,
                        "target": None,
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert "citation_statement_type" not in ref
    assert "citation_statement_number" not in ref


def test_semantic_with_citation_but_without_statement_mention_is_not_tagged(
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
                "references": [
                    {
                        "raw": "Glim's theorem [Fixture34]",
                        "kind": "semantic",
                        "citation": "[Fixture34]",
                        "target": None,
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert "citation_statement_type" not in ref
    assert "citation_statement_number" not in ref
    assert ref["citation_reference"]
    assert ref["citation_items"] == ["Fixture34"]
    assert ref["analysis_status"] == "citation"


def test_semantic_citation_index_not_mistaken_for_statement_number(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    {
                        "raw": "Glim's theorem [28]",
                        "kind": "semantic",
                        "citation": "[28]",
                        "target": None,
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert "citation_statement_type" not in ref
    assert "citation_statement_number" not in ref


def test_semantic_citation_with_internal_statement_number_still_parses(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    {
                        "raw": "[8, Lemma 1]",
                        "kind": "semantic",
                        "citation": "[8]",
                        "target": None,
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["citation_statement_type"] == "lemma"
    assert ref["citation_statement_number"] == "1"


def test_absolute_equation_like_reference_is_tagged(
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
                "references": [{"raw": "(2.1)", "kind": "absolute", "target": None}],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["equation_reference"]
    assert ref["equation_labels"] == ["2.1"]
    assert ref["resolved_index"] is None
    assert ref["analysis_status"] == "failure"


def test_equation_suffix_style_extracts_core_label(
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
                "references": [{"raw": "(4.4)(i)", "kind": "absolute", "target": None}],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["equation_reference"]
    assert ref["equation_labels"] == ["4.4"]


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
    assert ref["citation_items"] == ["2", "4"]
    assert ref["resolved_index"] is None
    assert ref["analysis_status"] == "citation"


def test_multi_bracket_citation_expands_to_multiple_references(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    {"raw": "[17], [15]", "kind": "absolute", "target": None}
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    refs = result["statements"][0]["references"]
    assert len(refs) == 2
    assert refs[0]["derived_from_raw"]
    assert refs[0]["derived_citation_item"] == "17"
    assert refs[1]["derived_citation_item"] == "15"
    assert refs[0]["analysis_status"] == "citation"
    assert refs[1]["analysis_status"] == "citation"


def test_assumption_range_resolves_to_multiple_indices(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Assumption",
                "author_label": "1",
                "system_number": "1",
                "references": [],
            },
            {
                "type": "Assumption",
                "author_label": "2",
                "system_number": "2",
                "references": [],
            },
            {
                "type": "Assumption",
                "author_label": "3",
                "system_number": "3",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "10",
                "system_number": "10",
                "references": [
                    {
                        "raw": "Assumptions 1-3",
                        "kind": "absolute",
                        "target": None,
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    refs = result["statements"][3]["references"]
    assert len(refs) == 3
    assert [ref["resolved_index"] for ref in refs] == [0, 1, 2]
    assert [ref["target"] for ref in refs] == ["1", "2", "3"]
    assert all(ref["raw"] == "Assumptions 1-3" for ref in refs)


def test_mixed_type_grouped_reference_resolves_multiple_statement_types(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Proposition",
                "author_label": "4.1",
                "system_number": "4.1",
                "references": [],
            },
            {
                "type": "Remark",
                "author_label": "4.2",
                "system_number": "4.2",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "10",
                "system_number": "10",
                "references": [
                    {
                        "raw": "Proposition 4.1 and Remark 4.2",
                        "kind": "absolute",
                        "target": None,
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    refs = result["statements"][2]["references"]
    assert len(refs) == 2
    assert [ref["resolved_index"] for ref in refs] == [0, 1]
    assert [ref["_parsed_type"] for ref in refs] == ["proposition", "remark"]
    assert all(ref["raw"] == "Proposition 4.1 and Remark 4.2" for ref in refs)


def test_grouped_reference_partial_resolution_preserves_resolved_members(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Lemma",
                "author_label": "2",
                "system_number": "2",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "10",
                "system_number": "10",
                "references": [
                    {
                        "raw": "Lemmas 2 and 3",
                        "kind": "absolute",
                        "target": None,
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    refs = result["statements"][1]["references"]
    assert len(refs) == 2
    assert refs[0]["resolved_index"] == 0
    assert refs[0]["target"] == "2"
    assert refs[1]["resolved_index"] is None
    assert refs[1]["target"] == "3"


def test_absolute_citation_style_statement_is_tagged(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    {
                        "raw": "[5], Thm. 2.10",
                        "kind": "absolute",
                        "citation": "[5]",
                        "target": None,
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["citation_statement_type"] == "theorem"
    assert ref["citation_statement_number"] == "2.10"
    assert ref["resolved_index"] is None
    assert ref["analysis_status"] == "citation"


def test_typed_label_normalization_resolves_subitem_forms(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Lemma",
                "author_label": "A.2",
                "system_number": "A.2",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "9",
                "system_number": "9",
                "references": [
                    {"raw": "Lemma A.2 (i)", "kind": "absolute", "target": None}
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    assert ref["resolved_index"] == 0
    assert ref["analysis_status"] == "success"


def test_statement_anchor_matching_respects_topk(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "papera",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "Anchor statement lorem ipsum alpha beta.",
                },
                {
                    "index": 1,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 1, 1, 2],
                    "polygon": [],
                    "content": "Anchor statement lorem ipsum alpha beta.",
                },
                {
                    "index": 2,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 2, 1, 3],
                    "polygon": [],
                    "content": "$$ z \\\\tag{2.1} $$",
                },
                {
                    "index": 3,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 3, 1, 4],
                    "polygon": [],
                    "content": "Anchor statement lorem ipsum alpha beta.",
                },
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "papera_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "statement": "Anchor statement lorem ipsum alpha beta.",
                "equations": [],
                "references": [{"raw": "(2.1)", "kind": "absolute", "target": None}],
            }
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir, bbox_anchor_topk=2)
    anchors = result["statements"][0]["references"][0]["equation_link"][
        "statement_anchor_bboxes"
    ]
    assert len(anchors) <= 2
    assert len(anchors) >= 1


def test_near_first_bbox_matching(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "papern",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "Referring statement anchor text.",
                },
                {
                    "index": 1,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 1, 1, 2],
                    "polygon": [],
                    "content": "$$ a \\\\tag{3.2} $$",
                },
            ],
            [
                {
                    "index": 0,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "$$ b \\\\tag{3.2} $$",
                }
            ],
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "papern_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Referring statement anchor text.",
                "equations": [],
                "references": [{"raw": "(3.2)", "kind": "absolute", "target": None}],
            }
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir, bbox_near_window=5)
    match = result["statements"][0]["references"][0]["equation_link"][
        "equation_bbox_matches"
    ][0]
    assert match["source"] == "near_bbox_tag"
    assert len(match["bbox_refs"]) >= 1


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


def test_parenthesized_bbox_equation_matching_works_without_tag(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paperp",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "As seen in (2.10), we proceed.",
                },
                {
                    "index": 1,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 1, 1, 2],
                    "polygon": [],
                    "content": "$$ f(x)=0 \\; (2.10) $$",
                },
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paperp_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "statement": "As seen in (2.10), we proceed.",
                "equations": [],
                "references": [{"raw": "(2.10)", "kind": "absolute", "target": None}],
            }
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    match = ref["equation_link"]["equation_bbox_matches"][0]
    assert match["source"] == "near_bbox_paren"
    assert match["bbox_refs"][0]["global_block_index"] == 1


def test_statement_equations_fallback_used_when_bbox_tag_missing(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paperf",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "Ref statement text.",
                }
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paperf_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Ref statement text.",
                "equations": [],
                "references": [{"raw": "(7.1)", "kind": "absolute", "target": None}],
            },
            {
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Target theorem statement.",
                "equations": ["(7.1)"],
                "references": [],
            },
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    match = ref["equation_link"]["equation_bbox_matches"][0]
    assert match["source"] == "statement_equations_fallback"
    assert ref["resolved_index"] == 1


def test_bbox_to_statement_association_success(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "papers",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "Referring statement anchor text.",
                },
                {
                    "index": 1,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 1, 1, 2],
                    "polygon": [],
                    "content": "filler words",
                },
                {
                    "index": 2,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 2, 1, 3],
                    "polygon": [],
                    "content": "more filler",
                },
                {
                    "index": 3,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 3, 1, 4],
                    "polygon": [],
                    "content": "$$ q \\\\tag{2.1} $$",
                },
                {
                    "index": 4,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 4, 1, 5],
                    "polygon": [],
                    "content": "Target statement phrase unique omega sigma.",
                },
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "papers_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Referring statement anchor text.",
                "equations": [],
                "references": [{"raw": "(2.1)", "kind": "absolute", "target": None}],
            },
            {
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Target statement phrase unique omega sigma.",
                "equations": [],
                "references": [],
            },
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["equation_link"]["status"] == "linked_statement"
    assert ref["resolved_index"] == 1


def test_bbox_only_when_statement_association_fails(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paperb",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "Ref anchor.",
                },
                {
                    "index": 1,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 1, 1, 2],
                    "polygon": [],
                    "content": "irrelevant filler one",
                },
                {
                    "index": 2,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 2, 1, 3],
                    "polygon": [],
                    "content": "irrelevant filler two",
                },
                {
                    "index": 3,
                    "label": "formula",
                    "native_label": "display_formula",
                    "bbox_2d": [0, 3, 1, 4],
                    "polygon": [],
                    "content": "$$ p \\\\tag{9.9} $$",
                },
                {
                    "index": 4,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 4, 1, 5],
                    "polygon": [],
                    "content": "random unrelated context",
                },
                {
                    "index": 5,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 5, 1, 6],
                    "polygon": [],
                    "content": "more unrelated context",
                },
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paperb_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Ref anchor.",
                "equations": [],
                "references": [{"raw": "(9.9)", "kind": "absolute", "target": None}],
            },
            {
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Completely different theorem words.",
                "equations": [],
                "references": [],
            },
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["equation_link"]["status"] == "linked_bbox_only"
    assert ref["resolved_index"] is None
    assert len(ref["equation_link"]["linked_bbox_refs"]) >= 1


def test_multi_label_equation_reference_resolves_all_labels(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path, _ = paper_artifacts.create_paper_with_bbox(
        "paperm",
        pages=[
            [
                {
                    "index": 0,
                    "label": "text",
                    "native_label": "text",
                    "bbox_2d": [0, 0, 1, 1],
                    "polygon": [],
                    "content": "Ref statement.",
                }
            ]
        ],
    )
    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paperm_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "statement": "Ref statement.",
                "equations": [],
                "references": [
                    {"raw": "(3.12)-(3.13)", "kind": "absolute", "target": None}
                ],
            },
            {
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "A theorem with first equation.",
                "equations": ["(3.12)"],
                "references": [],
            },
            {
                "type": "Proposition",
                "author_label": "3",
                "system_number": "3",
                "statement": "A proposition with second equation.",
                "equations": ["(3.13)"],
                "references": [],
            },
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    refs = result["statements"][0]["references"]
    assert len(refs) == 2
    assert [ref["resolved_index"] for ref in refs] == [1, 2]
    assert [ref["group_member_raw"] for ref in refs] == ["(3.12)", "(3.13)"]
    assert all(ref["raw"] == "(3.12)-(3.13)" for ref in refs)


def test_missing_bbox_file_degrades_to_statement_equations_fallback(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    source_path = paper_artifacts.write_split_source(
        "paperz",
        "paperz_part_001.md",
        text="dummy",
    )

    input_dir = paper_artifacts.resolver_llm_output_dir()
    paper_artifacts.write_llm_part(
        input_dir,
        "paperz_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": "1",
                "system_number": "1",
                "statement": "Reference statement.",
                "equations": [],
                "references": [{"raw": "(5.1)", "kind": "absolute", "target": None}],
            },
            {
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Theorem with equation 5.1.",
                "equations": ["(5.1)"],
                "references": [],
            },
        ],
        source_file=str(source_path),
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["resolved_index"] == 1
    assert not result["summary"]["bbox_index_loaded"]


def test_semantic_citation_reference_without_locator_is_captured(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    {
                        "raw": "Hedlund and Morse [5]",
                        "kind": "semantic",
                        "citation": "[5]",
                        "target": None,
                    }
                ],
            }
        ],
    )
    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["citation_reference"]
    assert ref["citation_items"] == ["5"]
    assert ref["analysis_status"] == "citation"


def test_semantic_named_theorem_locator_is_extracted(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    {
                        "raw": "Glim counting theorem [Fixture11, 3.6]",
                        "kind": "semantic",
                        "citation": "[Fixture11]",
                        "target": None,
                    }
                ],
            }
        ],
    )
    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["citation_items"] == ["Fixture11"]
    assert ref["citation_statement_type"] == "theorem"
    assert ref["citation_statement_number"] == "3.6"
    assert ref["citation_locator"] == "3.6"
    assert ref["citation_statement_name"] == "Glim counting theorem"
    assert ref["analysis_status"] == "citation"


def test_analysis_status_prefers_success_over_citation(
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
                "references": [],
            },
            {
                "type": "Remark",
                "author_label": "2",
                "system_number": "2",
                "references": [
                    {"raw": "Theorem 1 [5]", "kind": "absolute", "target": "1"}
                ],
            },
        ],
    )
    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    assert ref["resolved_index"] == 0
    assert ref["analysis_status"] == "success"


def test_semantic_locator_is_normalized_but_left_unresolved(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "1.6",
                "system_number": "1.6",
                "references": [],
            },
            {
                "type": "Remark",
                "author_label": "2",
                "system_number": "2",
                "references": [
                    {
                        "raw": "[AB16, Thm. 1.6]",
                        "kind": "semantic",
                        "citation": "[AB16]",
                        "target": None,
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    assert ref["citation_items"] == ["AB16"]
    assert ref["citation_locator"] == "1.6"
    assert ref.get("resolved_index") is None
    assert ref["resolution_method"] == "semantic_locator_deferred"
    assert ref["analysis_status"] == "citation"


def test_semantic_citation_command_items_are_normalized(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    {
                        "raw": r"See \cite{haka11}",
                        "kind": "semantic",
                        "citation": r"\cite{haka11}",
                        "target": None,
                    }
                ],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][0]["references"][0]
    assert ref["citation_items"] == ["haka11"]
    assert ref["analysis_status"] == "citation"


def test_absolute_sub_locator_is_preserved(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Lemma",
                "author_label": "4",
                "system_number": "4",
                "references": [],
            },
            {
                "type": "Remark",
                "author_label": "5",
                "system_number": "5",
                "references": [
                    {
                        "raw": "Lemma 4, item iii)",
                        "kind": "absolute",
                        "target": None,
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][1]["references"][0]
    assert ref["resolved_index"] == 0
    assert ref["sub_locator"] == "item iii"


def test_ambiguous_duplicate_absolute_candidates_stay_unresolved(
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
            }
        ],
    )
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_002.json",
        [
            {
                "type": "Definition",
                "author_label": "2",
                "system_number": "2",
                "references": [],
            }
        ],
    )
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_003.json",
        [
            {
                "type": "Remark",
                "author_label": "3",
                "system_number": "3",
                "references": [{"raw": "Lemma 1", "kind": "absolute", "target": None}],
            }
        ],
    )
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_004.json",
        [
            {
                "type": "Definition",
                "author_label": "4",
                "system_number": "4",
                "references": [],
            }
        ],
    )
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_005.json",
        [
            {
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "references": [],
            }
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][2]["references"][0]
    assert ref["resolved_index"] is None
    assert ref["resolution_method"] == "absolute_ambiguous_candidates"
    assert ref["candidate_resolutions"]


def test_equation_fallback_does_not_override_typed_statement_reference(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Proposition",
                "author_label": "1.1",
                "system_number": "1.1",
                "references": [],
            },
            {
                "type": "Lemma",
                "author_label": "2",
                "system_number": "2",
                "equations": ["1.1"],
                "references": [],
            },
            {
                "type": "Remark",
                "author_label": "3",
                "system_number": "3",
                "references": [
                    {
                        "raw": "Proposition 1.1, see (1.1)",
                        "kind": "absolute",
                        "target": None,
                    }
                ],
            },
        ],
    )

    result = resolve_directory(input_dir)
    ref = result["statements"][2]["references"][0]
    assert ref["resolved_index"] == 0


def test_summary_contains_analysis_metrics(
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
                "references": [],
            },
            {
                "type": "Remark",
                "author_label": "2",
                "system_number": "2",
                "references": [
                    {"raw": "Theorem 1", "kind": "absolute", "target": "1"},
                    {"raw": "[12]", "kind": "absolute", "target": None},
                    {
                        "raw": "the previous proof",
                        "kind": "relative",
                        "target": None,
                    },
                ],
            },
        ],
    )
    result = resolve_directory(input_dir)
    summary = result["summary"]
    assert summary["analysis_success_total"] == 1
    assert summary["analysis_citation_total"] == 1
    assert summary["analysis_failure_total"] == 1
    assert "analysis_by_kind" in summary
    assert summary["analysis_by_kind"]["relative"]["failure"] == 1


def test_non_dict_and_unknown_kind_references_are_rejected_at_boundary(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Remark",
                "author_label": "1",
                "system_number": "1",
                "references": [
                    "free-form reference note",
                    {"raw": "unclassified reference", "kind": 7},
                ],
            }
        ],
    )

    with pytest.raises(ValueError):
        resolve_directory(input_dir)


def test_handles_null_and_empty_fields_without_crash(
    paper_artifacts: PaperArtifactBuilder,
) -> None:
    input_dir = paper_artifacts.root
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_001.json",
        [
            {
                "type": "Definition",
                "author_label": None,
                "system_number": None,
                "references": [],
            },
            {
                "type": "Theorem",
                "references": None,
            },
        ],
    )
    paper_artifacts.write_llm_part(
        input_dir,
        "paper_part_002.json",
        "invalid",
        normalize_response=False,
    )

    result = resolve_directory(input_dir)
    assert len(result["statements"]) == 2
    assert result["summary"]["parts_processed"] == 1
    assert result["summary"]["parts_skipped"] == 1
    assert result["summary"]["references_total"] == 0
