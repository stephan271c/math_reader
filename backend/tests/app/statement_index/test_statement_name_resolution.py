from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, cast

import pytest

from app.documents.schemas import DocumentStatementNameIdentifier
from app.statement_index.identifier_presentations import (
    StatementNameIdentifierPresentation,
    StatementNameIdentifierProjection,
    statement_name_identifier_presentations,
)
from app.statement_index.mentions import parse_statement_name_mentions
from app.statement_index.resolution import (
    ParsedStatementName,
    StatementNameIdentifier,
    StatementNameIdentifierKind,
    StatementNameRegistryEntry,
    resolve_statement_name,
    statement_name_identifiers,
    statement_name_registry_entry,
)
from app.statement_index.normalization import normalize_statement_label_variants
from doc_processing.latex_utils.statements.types import (
    STATEMENT_ENVIRONMENTS,
    STATEMENT_NAME_IDENTIFIER_KINDS,
    TYPE_ALIASES,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "statement_name_resolution.json"
)
TYPE_VOCABULARY_PATH = (
    Path(__file__).resolve().parents[3]
    / "doc_processing"
    / "latex_utils"
    / "statements"
    / "statement_types.json"
)
GENERATED_FRONTEND_VOCABULARY_PATH = (
    Path(__file__).resolve().parents[4]
    / "frontend"
    / "src"
    / "sections"
    / "chat"
    / "citations"
    / "statement-types.generated.json"
)
GENERATED_FRONTEND_IDENTIFIER_TYPES_PATH = GENERATED_FRONTEND_VOCABULARY_PATH.with_name(
    "statement-name-identifier.generated.ts"
)


def _registry(case: dict[str, Any]) -> tuple[StatementNameRegistryEntry[str], ...]:
    return tuple(
        StatementNameRegistryEntry(
            target=target["id"],
            statement_index=target["statement_index"],
            canonical_type=target["canonical_type"],
            display_name=target["display_name"],
            identifiers=tuple(
                StatementNameIdentifier(
                    kind=cast(StatementNameIdentifierKind, identifier["kind"]),
                    normalized_label=identifier["normalized_label"],
                )
                for identifier in target["identifiers"]
            ),
        )
        for target in case["targets"]
    )


def _summary(case: dict[str, Any], *, reverse: bool) -> dict[str, Any] | None:
    registry = _registry(case)
    if reverse:
        registry = tuple(reversed(registry))
    resolution = resolve_statement_name(
        ParsedStatementName(
            raw_type=case["raw_type"],
            raw_label=case["raw_label"],
            parent_label=case.get("parent_label"),
            raw_name=case.get("raw_name", f"{case['raw_type']} {case['raw_label']}"),
        ),
        registry,
    )
    if resolution is None:
        return None
    return {
        "target_id": resolution.target,
        "method": resolution.method,
        "label_tier": resolution.label_normalization_tier,
        "label_kind": resolution.matched_label_kind,
        "canonical_type": resolution.canonical_type,
        "matched_alias": resolution.matched_alias,
        "type_edit_distance": resolution.type_edit_distance,
        "type_match_method": resolution.type_match_method,
        "candidate_count": resolution.candidate_count,
        "tied_candidate_count": resolution.tied_candidate_count,
        "ambiguous": resolution.ambiguous,
        "tie_breaker": resolution.tie_breaker,
        "alternatives": list(resolution.alternatives),
    }


FIXTURES = json.loads(FIXTURE_PATH.read_text())


def _expected_summary(case: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    target = next(
        target for target in case["targets"] if target["id"] == expected["target_id"]
    )
    method = expected["method"]
    direct_type_methods = {"exact", "exact_alias", "exact_plural", "type_typo"}
    if method in direct_type_methods:
        type_match_method = method
    elif method in {"parent_label_fallback", "duplicate_fallback"}:
        type_match_method = "exact"
    else:
        type_match_method = None
    matched_alias = (
        re.sub(r"[^a-z]", "", case["raw_type"].lower())
        if method in {"exact_alias", "exact_plural"}
        else None
    )
    tied_candidate_count = (
        len(expected.get("alternatives", [])) if expected["ambiguous"] else 1
    )
    return {
        "target_id": expected["target_id"],
        "method": method,
        "label_tier": expected["label_tier"],
        "label_kind": expected["label_kind"],
        "canonical_type": target["canonical_type"],
        "matched_alias": matched_alias,
        "type_edit_distance": expected.get("type_edit_distance"),
        "type_match_method": type_match_method,
        "candidate_count": expected.get("candidate_count", 1),
        "tied_candidate_count": tied_candidate_count,
        "ambiguous": expected["ambiguous"],
        "tie_breaker": expected["tie_breaker"],
        "alternatives": expected.get("alternatives", []),
    }


@pytest.mark.parametrize("case", FIXTURES["cases"], ids=lambda case: case["name"])
def test_shared_statement_name_resolution_fixture(case: dict[str, Any]) -> None:
    expected = case["expected"]
    for reverse in (False, True):
        actual = _summary(case, reverse=reverse)
        if expected is None:
            assert actual is None
            continue
        assert actual == _expected_summary(case, expected)


@pytest.mark.parametrize("case", FIXTURES["label_normalization_cases"])
def test_shared_statement_label_normalization_fixture(case: dict[str, Any]) -> None:
    assert [
        {"kind": variant.kind, "value": variant.value}
        for variant in normalize_statement_label_variants(
            case["raw_label"],
            parent_label=case["parent_label"],
        )
    ] == case["expected"]


def test_shared_statement_name_policy_keeps_transpositions_separate() -> None:
    assert FIXTURES["adjacent_transpositions"] is False


@pytest.mark.parametrize(
    "case",
    FIXTURES["mention_group_cases"],
    ids=lambda case: case["name"],
)
def test_shared_statement_name_mention_group_fixture(case: dict[str, Any]) -> None:
    text = case["text"]
    assert [
        {
            "raw_type": mention.raw_type,
            "raw_label": mention.raw_label,
            "matched_text": text[mention.start : mention.end],
        }
        for mention in parse_statement_name_mentions(text)
    ] == case["expected"]


@pytest.mark.parametrize(
    ("text", "labels"),
    [
        ("Lemmas 4.9 and 4.10", ("4.9", "4.10")),
        ("Lemmas 6,7,8,and Lemma 9", ("6", "7", "8", "9")),
        ("Lemma 1-2", ("1", "2")),
    ],
)
def test_grouped_mentions_resolve_every_exact_atomic_label(
    text: str,
    labels: tuple[str, ...],
) -> None:
    registry = tuple(
        StatementNameRegistryEntry(
            target=label,
            statement_index=index,
            canonical_type="lemma",
            display_name=f"Lemma {label}",
            identifiers=(
                StatementNameIdentifier(
                    kind="author_label",
                    normalized_label=label,
                ),
            ),
        )
        for index, label in enumerate(labels)
    )

    resolutions = [
        resolve_statement_name(
            ParsedStatementName(
                raw_type=mention.raw_type,
                raw_label=mention.raw_label,
                raw_name=text[mention.start : mention.end],
            ),
            registry,
        )
        for mention in parse_statement_name_mentions(text)
    ]

    assert [resolution.target for resolution in resolutions if resolution] == list(
        labels
    )


def test_structured_identifiers_take_precedence_over_legacy_flat_aliases() -> None:
    entry = statement_name_registry_entry(
        target="theorem-45",
        statement_index=4,
        statement_type="theorem",
        display_name="Theorem 4.5",
        author_label="4.5",
        system_number="T4.5",
        labels=({"kind": "alias", "type": "theorem", "label": "legacy-main"},),
        identifiers=(
            StatementNameIdentifier(
                kind="declared_alias",
                normalized_label="structured-main",
            ),
        ),
    )

    assert [
        (identifier.kind, identifier.normalized_label)
        for identifier in entry.identifiers
    ] == [("declared_alias", "structured-main")]
    assert (
        resolve_statement_name(
            ParsedStatementName(raw_type="theorem", raw_label="4.5"),
            (entry,),
        )
        is None
    )
    assert (
        resolve_statement_name(
            ParsedStatementName(raw_type="theorem", raw_label="structured-main"),
            (entry,),
        )
        is not None
    )


def test_typed_identifier_deduplication_retains_the_first_instance() -> None:
    first = StatementNameIdentifier(
        kind="declared_alias",
        normalized_label="structured-main",
    )
    duplicate = StatementNameIdentifier(
        kind="declared_alias",
        normalized_label="structured-main",
    )

    entry = statement_name_registry_entry(
        target="theorem-45",
        statement_index=4,
        statement_type="theorem",
        display_name="Theorem 4.5",
        author_label=None,
        system_number=None,
        identifiers=(first, duplicate),
    )

    assert entry.identifiers == (first,)
    assert entry.identifiers[0] is first


def test_raw_identifier_mappings_normalize_and_deduplicate() -> None:
    identifiers = statement_name_identifiers(
        (
            {"kind": "system_number", "label": "  T4.5  "},
            {"kind": "system_number", "label": "t4.5"},
            {"kind": "latex", "label": " Thm:Main "},
        )
    )

    assert [
        (identifier.kind, identifier.normalized_label) for identifier in identifiers
    ] == [
        ("system_number", "t4.5"),
        ("declared_alias", "thm:main"),
    ]


def test_statement_name_identifier_rejects_noncanonical_labels() -> None:
    with pytest.raises(ValueError, match="canonical"):
        StatementNameIdentifier(
            kind="author_label",
            normalized_label=" 4.5 ",
        )


def test_identifier_presentation_retains_validated_semantic_identity() -> None:
    identifier = StatementNameIdentifier(
        kind="declared_alias",
        normalized_label="thm:main",
    )
    presentation = StatementNameIdentifierPresentation(
        identifier,
        normalized_type=None,
        display_value="Thm:Main",
    )

    assert presentation.identifier is identifier
    assert presentation.to_payload() == {
        "kind": "declared_alias",
        "normalized_type": None,
        "normalized_label": "thm:main",
        "display_value": "Thm:Main",
    }
    projection = presentation.to_projection(DocumentStatementNameIdentifier)
    assert isinstance(projection, DocumentStatementNameIdentifier)
    assert isinstance(projection, StatementNameIdentifierProjection)
    assert projection.model_dump() == presentation.to_payload()


def test_document_identifier_projection_keeps_default_extra_ignore_policy() -> None:
    projection = DocumentStatementNameIdentifier.model_validate(
        {
            "kind": "declared_alias",
            "normalized_type": None,
            "normalized_label": "thm:main",
            "display_value": "Thm:Main",
            "ignored_boundary_field": True,
        }
    )

    assert projection.model_dump() == {
        "kind": "declared_alias",
        "normalized_type": None,
        "normalized_label": "thm:main",
        "display_value": "Thm:Main",
    }


def test_identifier_presentations_preserve_kind_order_deduplication_and_values() -> (
    None
):
    presentations = statement_name_identifier_presentations(
        labels=(
            {"kind": "author_label", "type": None, "label": "4.5"},
            {"kind": "author_label", "type": "theorem", "label": " 4.5 "},
            {"kind": "system_number", "type": None, "label": "T4.5"},
            {"kind": "latex", "type": None, "label": "Thm:Main"},
        ),
        statement_type=None,
        author_label="4.5",
        system_number="T4.5",
    )

    assert [presentation.to_payload() for presentation in presentations] == [
        {
            "kind": "author_label",
            "normalized_type": None,
            "normalized_label": "4.5",
            "display_value": "4.5",
        },
        {
            "kind": "system_number",
            "normalized_type": None,
            "normalized_label": "t4.5",
            "display_value": "T4.5",
        },
        {
            "kind": "declared_alias",
            "normalized_type": None,
            "normalized_label": "thm:main",
            "display_value": "thm:main",
        },
    ]


def test_legacy_flat_alias_adapter_retains_discoverable_identifiers() -> None:
    entry = statement_name_registry_entry(
        target="theorem-45",
        statement_index=4,
        statement_type="theorem",
        display_name="Theorem 4.5",
        author_label="4.5",
        system_number="T4.5",
        labels=({"kind": "latex", "type": "theorem", "label": "thm:main"},),
    )

    assert {
        (identifier.kind, identifier.normalized_label)
        for identifier in entry.identifiers
    } == {
        ("author_label", "4.5"),
        ("system_number", "t4.5"),
        ("declared_alias", "thm:main"),
    }


def test_shared_prose_aliases_do_not_expand_latex_environment_vocabulary() -> None:
    assert TYPE_ALIASES["assump"] == "assumption"
    assert TYPE_ALIASES["coro"] == "corollary"
    assert "assump" not in STATEMENT_ENVIRONMENTS["assumption"]
    assert "coro" not in STATEMENT_ENVIRONMENTS["corollary"]


def test_frontend_statement_type_vocabulary_is_generated_from_backend_source() -> None:
    vocabulary = json.loads(TYPE_VOCABULARY_PATH.read_text())
    assert json.loads(GENERATED_FRONTEND_VOCABULARY_PATH.read_text()) == vocabulary
    assert tuple(vocabulary["identifier_kinds"]) == STATEMENT_NAME_IDENTIFIER_KINDS
    generated_types = GENERATED_FRONTEND_IDENTIFIER_TYPES_PATH.read_text()
    assert all(
        f'"{kind}"' in generated_types for kind in STATEMENT_NAME_IDENTIFIER_KINDS
    )
