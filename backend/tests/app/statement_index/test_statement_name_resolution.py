from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pytest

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


FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "statement_name_resolution.json"
)
EXPECTED_SUMMARIES_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "statement_name_resolution_expected.tsv"
)
VOCABULARY_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "statement_index_vocabularies.json"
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
VOCABULARIES = json.loads(VOCABULARY_PATH.read_text())


def _duplicate_names(names: list[str]) -> list[str]:
    return sorted(name for name, count in Counter(names).items() if count > 1)


def _load_expected_summaries(
    path: Path = EXPECTED_SUMMARIES_PATH,
    *,
    cases: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any] | None]:
    fixture_cases = FIXTURES["cases"] if cases is None else cases
    json_names = [case["name"] for case in fixture_cases]
    duplicate_json_names = _duplicate_names(json_names)
    if duplicate_json_names:
        raise ValueError(
            f"duplicate JSON statement-name case names: {duplicate_json_names}"
        )

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    tsv_names = [row["name"] for row in rows]
    duplicate_tsv_names = _duplicate_names(tsv_names)
    if duplicate_tsv_names:
        raise ValueError(
            f"duplicate TSV statement-name case names: {duplicate_tsv_names}"
        )
    missing_names = sorted(set(json_names) - set(tsv_names))
    extra_names = sorted(set(tsv_names) - set(json_names))
    if missing_names or extra_names:
        raise ValueError(
            "statement-name TSV names must exactly match JSON cases: "
            f"missing={missing_names}, extra={extra_names}"
        )

    expected: dict[str, dict[str, Any] | None] = {}
    for row in rows:
        if row["status"] == "unresolved":
            expected[row["name"]] = None
            continue
        expected[row["name"]] = {
            "target_id": row["target_id"],
            "method": row["method"],
            "label_tier": row["label_tier"],
            "label_kind": row["label_kind"],
            "canonical_type": None
            if row["canonical_type"] == "-"
            else row["canonical_type"],
            "matched_alias": None
            if row["matched_alias"] == "-"
            else row["matched_alias"],
            "type_edit_distance": None
            if row["type_edit_distance"] == "-"
            else int(row["type_edit_distance"]),
            "type_match_method": None
            if row["type_match_method"] == "-"
            else row["type_match_method"],
            "candidate_count": int(row["candidate_count"]),
            "tied_candidate_count": int(row["tied_candidate_count"]),
            "ambiguous": row["ambiguous"] == "true",
            "tie_breaker": row["tie_breaker"],
            "alternatives": (
                []
                if row["alternatives"] == "-"
                else [int(value) for value in row["alternatives"].split(",")]
            ),
        }
    return expected


EXPECTED_SUMMARIES = _load_expected_summaries()


def test_expected_summary_loader_rejects_duplicate_json_case_names() -> None:
    duplicate_cases = [*FIXTURES["cases"], FIXTURES["cases"][0]]

    with pytest.raises(ValueError, match="duplicate JSON statement-name case names"):
        _load_expected_summaries(cases=duplicate_cases)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate", "duplicate TSV statement-name case names"),
        ("extra", "extra=\\['unexpected TSV case'\\]"),
        ("missing", "missing=\\['nearby numeric labels are not repaired'\\]"),
    ],
)
def test_expected_summary_loader_rejects_non_exact_tsv_case_sets(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    lines = EXPECTED_SUMMARIES_PATH.read_text(encoding="utf-8").splitlines()
    if mutation == "duplicate":
        lines.append(lines[1])
    elif mutation == "extra":
        extra = lines[1].split("\t")
        extra[0] = "unexpected TSV case"
        lines.append("\t".join(extra))
    else:
        lines.pop()
    path = tmp_path / "expected.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _load_expected_summaries(path)


@pytest.mark.parametrize("case", FIXTURES["cases"], ids=lambda case: case["name"])
def test_shared_statement_name_resolution_fixture(case: dict[str, Any]) -> None:
    expected = EXPECTED_SUMMARIES[case["name"]]
    for reverse in (False, True):
        actual = _summary(case, reverse=reverse)
        if expected is None:
            assert actual is None
            continue
        assert actual == expected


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
            identifiers=(
                ()
                if author_label is None
                else (
                    StatementNameIdentifier(
                        kind="author_label",
                        normalized_label=author_label,
                    ),
                )
            ),
        )
        for target, statement_index, statement_type, display_name, author_label in rows
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Use Theorem 4.5.", True),
        ("Use theorem   4.5.", True),
        ("Use Thm. 4.5.", True),
        ("Use Theorems 4.5.", True),
        ("Use Theorm 4.5.", False),
        ("Use Lemma 4.5.", False),
        ("Use Theorem 4.6.", False),
        ("Use Theorem 5.", False),
        ("Use Theorem main:result.", False),
        ("Use Theorem 4.5(a).", False),
        ("Use Theorem 4-5.", False),
        ("Use Statement 4.5.", False),
        ("Use 4.5.", False),
    ],
)
def test_occurrence_resolver_requires_displayed_type_and_label(
    text: str,
    expected: bool,
) -> None:
    registry = (
        statement_name_registry_entry(
            target="theorem-45",
            statement_index=4,
            statement_type="theorem",
            display_name="Theorem 4.5",
            identifiers=(
                StatementNameIdentifier(kind="author_label", normalized_label="4.5"),
                StatementNameIdentifier(kind="system_number", normalized_label="5"),
                StatementNameIdentifier(
                    kind="declared_alias", normalized_label="main:result"
                ),
            ),
        ),
    )

    occurrences = resolve_statement_name_occurrences(text, registry)

    assert [item.resolution.target for item in occurrences] == (
        ["theorem-45"] if expected else []
    )


def test_occurrence_resolver_does_not_link_group_order_to_internal_statement_number() -> (
    None
):
    registry = (
        statement_name_registry_entry(
            target="corollary-26",
            statement_index=7,
            statement_type="corollary",
            display_name="Corollary 2.6",
            identifiers=(
                StatementNameIdentifier(kind="author_label", normalized_label="2.6"),
                StatementNameIdentifier(kind="system_number", normalized_label="8"),
            ),
        ),
    )
    text = (
        "The dihedral group of order 8 [source:ext_007]. "
        "Corollary 8 is an internal number; see Corollary 2.6."
    )

    occurrences = resolve_statement_name_occurrences(text, registry)

    assert [text[item.start : item.end] for item in occurrences] == ["Corollary 2.6"]
    assert occurrences[0].resolution.target == "corollary-26"


@pytest.mark.parametrize("display_name", ["Theorem 5", "Theorem 4.5(a)"])
def test_occurrence_resolver_accepts_exact_displayed_system_number_or_subpart(
    display_name: str,
) -> None:
    registry = _occurrence_registry(("theorem", 4, "theorem", display_name, None))

    occurrences = resolve_statement_name_occurrences(f"See {display_name}.", registry)

    assert [item.resolution.target for item in occurrences] == ["theorem"]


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


def test_occurrence_resolver_ignores_generic_untyped_display_names() -> None:
    text = "The MAIN   RESULT settles the question; main resulting does not."
    registry = _occurrence_registry(
        ("main-result", 3, None, "Main result", None),
    )

    assert resolve_statement_name_occurrences(text, registry) == ()


def test_occurrence_resolver_abstains_from_duplicate_names_in_any_registry_order() -> (
    None
):
    registry = _occurrence_registry(
        ("later", 9, "theorem", "Theorem 4.5", "4.5"),
        ("earlier", 2, "theorem", "Theorem 4.5", "4.5"),
    )

    for candidate_registry in (registry, tuple(reversed(registry))):
        assert (
            resolve_statement_name_occurrences("Use Theorem 4.5.", candidate_registry)
            == ()
        )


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


def test_structured_identifiers_are_the_only_resolver_authority() -> None:
    entry = statement_name_registry_entry(
        target="theorem-45",
        statement_index=4,
        statement_type="theorem",
        display_name="Theorem 4.5",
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


@pytest.mark.parametrize("case", VOCABULARIES["prose_alias_cases"])
def test_external_prose_alias_vocabulary_resolves_publicly(
    case: dict[str, str],
) -> None:
    registry = (
        statement_name_registry_entry(
            target="target",
            statement_index=0,
            statement_type=case["canonical_type"],
            display_name=f"{case['canonical_type'].title()} 1",
            identifiers=(
                StatementNameIdentifier(
                    kind="author_label",
                    normalized_label="1",
                ),
            ),
        ),
    )

    resolution = resolve_statement_name(
        ParsedStatementName(
            raw_type=case["raw_type"],
            raw_label="1",
            raw_name=f"{case['raw_type']} 1",
        ),
        registry,
    )

    assert resolution is not None
    assert resolution.canonical_type == case["canonical_type"]
    assert resolution.method == "exact_alias"
