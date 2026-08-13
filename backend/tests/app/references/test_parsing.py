from __future__ import annotations

import pytest

from app.references.parsing import (
    parse_nlab_document,
    parse_reference_file,
    parse_stacks_document,
)


def test_nlab_parser_preserves_projection_and_builds_lead_heading_tree() -> None:
    source = (
        "Lead with $\\mathbb{R} \\to X$ and [[unsupported directive]].\n\n"
        "# Main topic\n"
        "Main introduction.\n\n"
        "## Definition\n"
        "$$\\int_0^1 x^2 \\, dx$$\n"
        "## Consequence\n"
        "Text.\n"
        "# Other topic\n"
        "End.\n"
    )

    document = parse_nlab_document("pages/smooth_space.md", source)

    assert document.raw_source == source
    assert document.markdown == source
    assert document.readable_markdown == source
    assert document.title == "smooth space"
    assert document.canonical_url.endswith("smooth+space")
    assert [section.kind for section in document.sections] == [
        "lead",
        "section",
        "section",
        "section",
        "section",
    ]
    lead, main, definition, consequence, other = document.sections
    assert lead.content == source[: source.index("# Main topic")]
    assert main.heading_path == ("Main topic",)
    assert main.parent_key is None
    assert definition.heading_path == ("Main topic", "Definition")
    assert definition.parent_key == main.key
    assert consequence.parent_key == main.key
    assert other.parent_key is None
    assert "$$\\int_0^1 x^2 \\, dx$$" in definition.content
    assert all(
        source[section.start_offset : section.end_offset] == section.content
        for section in document.sections
    )


def test_nlab_parser_ignores_markdown_headings_inside_fences() -> None:
    source = "Before.\n\n```text\n# not a heading\n```\n\n# Actual\nBody.\n"

    document = parse_nlab_document("fences.md", source)

    assert [section.title for section in document.sections] == ["Lead", "Actual"]
    assert "# not a heading" in document.sections[0].content


def test_stacks_parser_preserves_tex_and_links_tagged_statement_and_proof() -> None:
    source = r"""\title{Fixture descent}
\section{Synthetic presentation}
Intro with $X \times_S T$.
\begin{lemma}[Fixture transport of synthetic presentation]
\label{lemma-synthetic-presentation}
Let $f : X \to S$ be a morphism.
\end{lemma}
\begin{proof}
Use the equality $X_T = X \times_S T$ unchanged.
\end{proof}
\subsection{Afterward}
More text.
"""

    document = parse_stacks_document(
        "descent.tex",
        source,
        tags={"lemma-synthetic-presentation": "Z0HT"},
    )

    assert document.raw_source == source
    assert document.markdown == source
    assert document.title == "Fixture descent"
    statement = next(section for section in document.sections if section.tag == "Z0HT")
    proof = next(section for section in document.sections if section.kind == "proof")
    heading = next(
        section
        for section in document.sections
        if section.title == "Synthetic presentation"
    )
    subsection = next(
        section for section in document.sections if section.title == "Afterward"
    )
    assert statement.key == "tag:Z0HT"
    assert statement.kind == "tagged_statement"
    assert statement.parent_key == heading.key
    assert statement.content == source[statement.start_offset : statement.end_offset]
    assert "$f : X \\to S$" in statement.content
    assert proof.linked_section_keys == (statement.key,)
    assert statement.linked_section_keys == (proof.key,)
    assert proof.content == source[proof.start_offset : proof.end_offset]
    assert subsection.parent_key == heading.key


def test_stacks_parser_accepts_reverse_tag_map_and_ignores_commented_structure() -> (
    None
):
    source = r"""% \section{Fake}
\section{Real}
% \begin{lemma}\label{fake}\end{lemma}
\begin{definition}\label{definition-real}Exact $\alpha \leq \beta$.\end{definition}
"""

    document = parse_stacks_document(
        "real.tex", source, tags={"Z1AB": "definition-real"}
    )

    assert [
        section.title for section in document.sections if section.kind == "section"
    ] == ["Real"]
    statement = next(section for section in document.sections if section.tag)
    assert statement.tag == "Z1AB"
    assert "Exact $\\alpha \\leq \\beta$" in statement.content


def test_parser_dispatch_rejects_unadmitted_sources() -> None:
    assert parse_reference_file("nlab", "page.md", "Lead.").source == "nlab"
    assert parse_reference_file("stacks", "page.tex", "Text.").source == "stacks"
    with pytest.raises(ValueError, match="unsupported reference source"):
        parse_reference_file("wikipedia", "page", "Text.")
