from unittest.mock import patch

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_parser import (
    reference_linking,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.contracts import (
    ReferenceResolutionResult,
)


def _link_rows(statements):
    return reference_linking.link_references(
        statements,
        equation_candidates=[],
        bibliography_registry={},
        non_math_label_scopes={},
        non_math_label_objects={},
        aux_label_to_number={},
        aux_bib_key_to_marker={},
        aux_compile_available=True,
        reference_policy=ReferencePolicy(),
        global_label_index={},
    )


def test_link_references_calls_resolver_without_source_statement_index() -> None:
    calls = []

    def fake_resolve_reference_mention(mention, targets, *, policy=None):
        calls.append((mention, targets, policy))
        return ReferenceResolutionResult(
            mention=mention,
            status="unlinked",
            reason="not_found",
            candidate_count=0,
        )

    statements = [
        {
            "index": 3,
            "type": "remark",
            "statement": r"See \ref{missing}.",
            "proof": None,
        }
    ]

    with patch.object(
        reference_linking,
        "resolve_reference_mention",
        fake_resolve_reference_mention,
    ):
        ref_objects = reference_linking.link_references(
            statements,
            equation_candidates=[],
            bibliography_registry={},
            non_math_label_scopes={},
            non_math_label_objects={},
            aux_label_to_number={},
            aux_bib_key_to_marker={},
            aux_compile_available=True,
            reference_policy=ReferencePolicy(),
            global_label_index={},
        )

    assert len(calls) == 1
    assert ref_objects == []
    assert statements[0]["references"][0]["resolution_status"] == "unlinked"


def test_link_references_passes_aux_map_only_to_statement_index_builder() -> None:
    calls = []

    def fake_enrich_tex_reference_target_index(index, **kwargs):
        calls.append((index, kwargs))
        return index

    statements = [
        {
            "index": 3,
            "type": "remark",
            "statement": "No refs.",
            "proof": None,
        }
    ]

    with patch.object(
        reference_linking,
        "enrich_tex_reference_target_index",
        fake_enrich_tex_reference_target_index,
    ):
        ref_objects = reference_linking.link_references(
            statements,
            equation_candidates=[],
            bibliography_registry={},
            non_math_label_scopes={},
            non_math_label_objects={},
            aux_label_to_number={" Eq:Aux ": " { 3.14 } "},
            aux_bib_key_to_marker={},
            aux_compile_available=True,
            reference_policy=ReferencePolicy(),
            global_label_index={},
        )

    assert ref_objects == []
    assert len(calls) == 1
    target_index, enrich_kwargs = calls[0]
    assert "aux_label_to_number" not in enrich_kwargs
    assert target_index.aux_label_to_number == {"eq:aux": "3.14"}
    assert target_index.aux_number_to_labels == {"3.14": ["eq:aux"]}


def test_link_references_rejects_missing_statement_field_without_mutation() -> None:
    statements = [{"index": 3, "type": "remark", "proof": None}]

    with pytest.raises(ValueError, match="statement must be a string"):
        _link_rows(statements)

    assert "references" not in statements[0]


def test_link_references_rejects_non_string_statement_field() -> None:
    statements = [{"index": 3, "type": "remark", "statement": 123, "proof": None}]

    with pytest.raises(ValueError, match="statement must be a string"):
        _link_rows(statements)


def test_link_references_accepts_none_proof() -> None:
    statements = [
        {"index": 3, "type": "remark", "statement": "No refs.", "proof": None}
    ]

    ref_objects = _link_rows(statements)

    assert ref_objects == []
    assert statements[0]["references"] == []


def test_link_references_rejects_non_string_proof() -> None:
    statements = [{"index": 3, "type": "remark", "statement": "No refs.", "proof": 123}]

    with pytest.raises(ValueError, match="proof must be string|null"):
        _link_rows(statements)


def test_link_references_rejects_bool_index() -> None:
    statements = [
        {"index": True, "type": "remark", "statement": "No refs.", "proof": None}
    ]

    with pytest.raises(ValueError, match="index must be an int"):
        _link_rows(statements)


def test_link_references_rejects_missing_index() -> None:
    statements = [{"type": "remark", "statement": "No refs.", "proof": None}]

    with pytest.raises(ValueError, match="index must be an int"):
        _link_rows(statements)


def test_link_references_rejects_malformed_internal_reference_payload() -> None:
    statements = [
        {
            "index": 3,
            "type": "remark",
            "statement": r"See \ref{missing}.",
            "proof": None,
        }
    ]

    with patch.object(
        reference_linking,
        "extract_references_from_text",
        return_value=[{"kind": "absolute"}],
    ):
        with pytest.raises(
            ValueError,
            match=(
                "internal reference payload for statement index 3 "
                "is missing parseable raw text"
            ),
        ):
            reference_linking.link_references(
                statements,
                equation_candidates=[],
                bibliography_registry={},
                non_math_label_scopes={},
                non_math_label_objects={},
                aux_label_to_number={},
                aux_bib_key_to_marker={},
                aux_compile_available=True,
                reference_policy=ReferencePolicy(),
                global_label_index={},
            )
