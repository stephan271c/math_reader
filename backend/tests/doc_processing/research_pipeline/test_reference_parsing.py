from __future__ import annotations

from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.mentions import (
    parse_reference_mention,
)


def test_parse_reference_mention_returns_object_for_representative_refs() -> None:
    command = parse_reference_mention(r"\eqref{eq:main}")
    absolute = parse_reference_mention("Theorem 2.1")
    equation = parse_reference_mention("(3.4)")
    citation = parse_reference_mention(r"\cite{Smith24}")

    assert command is not None
    assert command.command == "eqref"
    assert command.label == "eq:main"
    assert absolute is not None
    assert absolute.ref_type == "theorem"
    assert absolute.locator == "2.1"
    assert equation is not None
    assert equation.equation_labels == ("3.4",)
    assert citation is not None
    assert citation.citation_items == ("Smith24",)


def test_parse_reference_mention_extracts_prefix_citation_locator() -> None:
    mention = parse_reference_mention("Theorem 2.1 [AB16]")

    assert mention is not None
    assert mention.kind == "semantic"
    assert mention.citation_items == ("AB16",)
    assert mention.ref_type == "theorem"
    assert mention.locator == "2.1"
    assert mention.metadata["citation_statement_type"] == "theorem"
    assert mention.metadata["citation_statement_number"] == "2.1"
    assert mention.metadata["citation_locator"] == "2.1"


def test_parse_reference_mention_extracts_grouped_citation_locator() -> None:
    mention = parse_reference_mention("[AB16, Theorem 2.1]")

    assert mention is not None
    assert mention.kind == "semantic"
    assert mention.citation_items == ("AB16",)
    assert mention.ref_type == "theorem"
    assert mention.locator == "2.1"
    assert mention.metadata["citation_statement_type"] == "theorem"
    assert mention.metadata["citation_statement_number"] == "2.1"
    assert mention.metadata["citation_locator"] == "2.1"
