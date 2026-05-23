from __future__ import annotations

from doc_processing.latex_utils.references.parsing import (
    extract_citation_items,
    extract_citation_token,
    extract_locator_from_citation_group,
    parse_citation_command_items,
    parse_assumption_labels,
    parse_citation_groups,
    parse_pure_citation,
    should_skip_semantic_citation_parse,
)


def test_parse_citation_groups_with_locator_payload() -> None:
    groups = parse_citation_groups("[AB16, Thm. 1.6]")
    assert groups == [
        {
            "payload": "AB16, Thm. 1.6",
            "citation_items": ["AB16"],
            "locator_text": "Thm. 1.6",
        }
    ]


def test_multi_bracket_citation_groups_are_preserved() -> None:
    groups = parse_citation_groups("[17], [15]")
    assert [group["payload"] for group in groups] == ["17", "15"]
    assert [group["citation_items"] for group in groups] == [["17"], ["15"]]


def test_parse_citation_groups_accepts_colon_keys() -> None:
    groups = parse_citation_groups("[foo:bar, Thm. 1.6]")
    assert groups == [
        {
            "payload": "foo:bar, Thm. 1.6",
            "citation_items": ["foo:bar"],
            "locator_text": "Thm. 1.6",
        }
    ]


def test_extract_citation_token_uses_existing_or_first_group() -> None:
    assert extract_citation_token("[AB16, Thm. 1.6]", "[AB16]") == "[AB16]"
    assert extract_citation_token("[AB16, Thm. 1.6]", None) == "[AB16, Thm. 1.6]"
    assert extract_citation_token("not a citation", None) is None


def test_parse_pure_citation_only_accepts_pure_brackets() -> None:
    assert parse_pure_citation("[2, 4]") == ["2", "4"]
    assert parse_pure_citation("Theorem [2, 4]") == []


def test_parse_assumption_labels_expands_range_and_normalizes_zero_padding() -> None:
    assert parse_assumption_labels("Assumptions 1-3 and 05") == ["1", "2", "3", "5"]
    assert parse_assumption_labels("Lemma 2.1") == []


def test_should_skip_semantic_citation_parse_for_numeric_citation_index_only() -> None:
    assert should_skip_semantic_citation_parse("Glim's theorem [28]", "[28]", "28")
    assert not should_skip_semantic_citation_parse("Glim's theorem [28]", "[28]", "2.8")
    assert not should_skip_semantic_citation_parse("Glim's theorem [28]", "[28]", "29")


def test_extract_locator_from_citation_group_handles_typed_and_numeric_locators() -> (
    None
):
    assert extract_locator_from_citation_group({"locator_text": "Thm. 1.6"}) == "1.6"
    assert extract_locator_from_citation_group({"locator_text": "3.6"}) == "3.6"
    assert extract_locator_from_citation_group({"locator_text": "appendix"}) is None


def test_parse_citation_command_items_supports_latex_cite_forms() -> None:
    assert parse_citation_command_items(r"\cite{AB12, CD34}") == ["AB12", "CD34"]


def test_extract_citation_items_combines_bracket_and_command_sources() -> None:
    assert extract_citation_items(r"See \cite{AB12}", r"\cite{AB12, CD34}") == [
        "AB12",
        "CD34",
    ]


def test_extract_citation_items_combines_brackets_and_commands_in_one_source() -> None:
    assert extract_citation_items(r"See [AB12] and \cite{CD34}") == [
        "AB12",
        "CD34",
    ]


def test_extract_citation_items_ignores_cite_optional_note_brackets() -> None:
    assert extract_citation_items(r"See [AB12] and \cite[see][Thm. 1]{CD34}") == [
        "AB12",
        "CD34",
    ]


def test_malformed_bracket_citation_groups_are_ignored_or_best_effort() -> None:
    assert parse_citation_groups("[AB12, Thm. 1.6") == []
    assert parse_citation_groups("[]") == []
    assert parse_citation_groups("[, ]") == []
    assert parse_citation_groups("[[AB12], Thm. 1.6]") == [
        {"payload": "[AB12", "citation_items": [], "locator_text": "[AB12"}
    ]


def test_citation_commands_ignore_empty_keys_and_optional_notes() -> None:
    assert parse_citation_command_items(r"\cite{}") == []
    assert parse_citation_command_items(r"\cite{AB12,}") == ["AB12"]
    assert parse_citation_command_items(r"\cite[see][Thm. 1]{AB12}") == ["AB12"]
    assert parse_citation_command_items(r"\notcite{AB12}") == []
    assert extract_citation_items(r"\cite[see][Thm. 1]{AB12}") == ["AB12"]
