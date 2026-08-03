from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, cast

import pytest

from app.statement_index.identifier_presentations import (
    StatementNameIdentifierPresentation,
    StatementNameIdentifierProjection,
    statement_name_identifier_presentations,
)
from app.statement_index.mentions import (
    parse_statement_name_mentions,
    python_span_to_utf16,
    resolve_statement_name_occurrences,
)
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
    TYPE_ALIASES,
)


class _IdentifierProjection(StatementNameIdentifierProjection):
    """Concrete boundary used to exercise generic identifier projection."""


FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "statement_name_resolution.json"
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


def _occurrence_registry(
    *rows: tuple[str, int, str | None, str | None, str | None],
) -> tuple[StatementNameRegistryEntry[str], ...]:
    return tuple(
        statement_name_registry_entry(
            target=target,
            statement_index=statement_index,
            statement_type=statement_type,
            display_name=display_name,
            author_label=author_label,
            system_number=None,
        )
        for target, statement_index, statement_type, display_name, author_label in rows
    )


@pytest.mark.parametrize(
    ("text", "canonical_type", "identifier_kind", "identifier_label", "expected"),
    [
        (
            "Use Theorem 4.5.",
            "theorem",
            "author_label",
            "4.5",
            ("exact", "author_label", "exact"),
        ),
        (
            "Use Thm 4.5.",
            "theorem",
            "author_label",
            "4.5",
            ("exact_alias", "author_label", "exact"),
        ),
        (
            "Use Theorems 4.5.",
            "theorem",
            "author_label",
            "4.5",
            ("exact_plural", "author_label", "exact"),
        ),
        (
            "Use Theorm 4.5.",
            "theorem",
            "author_label",
            "4.5",
            ("type_typo", "author_label", "exact"),
        ),
        (
            "Use Theorem T4.5.",
            "theorem",
            "system_number",
            "t4.5",
            ("exact", "system_number", "exact"),
        ),
        (
            "Use Theorem main:result.",
            "theorem",
            "declared_alias",
            "main:result",
            ("exact", "declared_alias", "exact"),
        ),
        (
            "Use Theorem 4.5(a).",
            "theorem",
            "author_label",
            "4.5",
            ("parent_label_fallback", "author_label", "parent_subitem"),
        ),
        ("Use Theorem 4.6.", "theorem", "author_label", "4.5", None),
        ("Use Lemma 4.5.", "theorem", "author_label", "4.5", None),
    ],
)
def test_occurrence_resolver_composes_parser_with_semantic_policy(
    text: str,
    canonical_type: str,
    identifier_kind: StatementNameIdentifierKind,
    identifier_label: str,
    expected: tuple[str, str, str] | None,
) -> None:
    registry = (
        StatementNameRegistryEntry(
            target="target",
            statement_index=1,
            canonical_type=canonical_type,
            display_name="Theorem 4.5",
            identifiers=(
                StatementNameIdentifier(
                    kind=identifier_kind,
                    normalized_label=identifier_label,
                ),
            ),
        ),
    )

    occurrences = resolve_statement_name_occurrences(text, registry)

    if expected is None:
        assert occurrences == ()
        return
    assert len(occurrences) == 1
    resolution = occurrences[0].resolution
    assert (
        resolution.method,
        resolution.matched_label_kind,
        resolution.label_normalization_tier,
    ) == expected


def test_occurrence_resolver_retains_repeated_mentions_of_same_target() -> None:
    text = "Theorem 4.5, then Theorem 4.5."
    registry = _occurrence_registry(("theorem-45", 4, "theorem", "Theorem 4.5", "4.5"))

    occurrences = resolve_statement_name_occurrences(text, registry)

    assert [occurrence.resolution.target for occurrence in occurrences] == [
        "theorem-45",
        "theorem-45",
    ]
    assert [text[item.start : item.end] for item in occurrences] == [
        "Theorem 4.5",
        "Theorem 4.5",
    ]
    assert [item.overlap_group for item in occurrences] == [None, None]


@pytest.mark.parametrize(
    ("text", "labels", "surfaces"),
    [
        (
            "Lemmas 4.9 and 4.10",
            ("4.9", "4.10"),
            ("Lemmas 4.9", "4.10"),
        ),
        (
            "Lemma 9-11",
            ("9", "10", "11"),
            ("Lemma 9-11", "Lemma 9-11", "Lemma 9-11"),
        ),
    ],
)
def test_occurrence_resolver_preserves_grouped_atoms_and_shared_overlap_group(
    text: str,
    labels: tuple[str, ...],
    surfaces: tuple[str, ...],
) -> None:
    registry = _occurrence_registry(
        *(
            (f"lemma-{label}", index, "lemma", f"Lemma {label}", label)
            for index, label in enumerate(labels)
        )
    )

    occurrences = resolve_statement_name_occurrences(text, registry)

    assert [occurrence.resolution.target for occurrence in occurrences] == [
        f"lemma-{label}" for label in labels
    ]
    assert [text[item.start : item.end] for item in occurrences] == list(surfaces)
    overlap_groups = {item.overlap_group for item in occurrences}
    assert len(overlap_groups) == 1
    assert None not in overlap_groups


def test_occurrence_resolver_scans_exact_untyped_display_names() -> None:
    text = "The MAIN   RESULT settles the question; main resulting does not."
    registry = _occurrence_registry(
        ("main-result", 3, None, "Main result", None),
    )

    occurrences = resolve_statement_name_occurrences(text, registry)

    assert len(occurrences) == 1
    occurrence = occurrences[0]
    assert text[occurrence.start : occurrence.end] == "MAIN   RESULT"
    assert occurrence.resolution.target == "main-result"
    assert occurrence.resolution.method == "exact_untyped_name"
    assert occurrence.resolution.matched_label_kind == "name"


def test_occurrence_resolver_is_invariant_to_registry_permutation() -> None:
    text = "Use Theorem 4.5."
    registry = _occurrence_registry(
        ("later", 9, "theorem", "Theorem 4.5", "4.5"),
        ("earlier", 2, "theorem", "Theorem 4.5", "4.5"),
    )

    summaries = []
    for candidate_registry in (registry, tuple(reversed(registry))):
        occurrence = resolve_statement_name_occurrences(text, candidate_registry)[0]
        summaries.append(
            (
                occurrence.resolution.target,
                occurrence.resolution.to_metadata(),
            )
        )

    assert summaries[0] == summaries[1]
    assert summaries[0][0] == "earlier"
    assert summaries[0][1] == {
        "target_statement_index": 2,
        "method": "duplicate_fallback",
        "matched_label_kind": "author_label",
        "label_normalization_tier": "exact",
        "canonical_type": "theorem",
        "matched_alias": None,
        "type_edit_distance": None,
        "type_match_method": "exact",
        "candidate_count": 2,
        "tied_candidate_count": 2,
        "ambiguous": True,
        "tie_breaker": "statement_index",
        "alternatives": [2, 9],
    }


def test_occurrence_python_span_converts_astral_prefix_to_utf16_offsets() -> None:
    text = "😀 Prelude: Theorem 4.5 after 🧭."
    registry = _occurrence_registry(("theorem-45", 4, "theorem", "Theorem 4.5", "4.5"))

    occurrence = resolve_statement_name_occurrences(text, registry)[0]

    assert (occurrence.start, occurrence.end) == (11, 22)
    assert text[occurrence.start : occurrence.end] == "Theorem 4.5"
    assert python_span_to_utf16(
        text,
        start=occurrence.start,
        end=occurrence.end,
    ) == (12, 23)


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
    projection = presentation.to_projection(_IdentifierProjection)
    assert isinstance(projection, _IdentifierProjection)
    assert isinstance(projection, StatementNameIdentifierProjection)
    assert projection.model_dump() == presentation.to_payload()


def test_identifier_projection_keeps_default_extra_ignore_policy() -> None:
    projection = _IdentifierProjection.model_validate(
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
