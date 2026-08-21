from __future__ import annotations

import pytest

from app.external_sources.parsing import (
    parse_nlab_document,
    parse_external_source_file,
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
        "statement",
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


def test_nlab_parser_owns_balanced_environments_labels_and_multiple_proofs() -> None:
    source = r"""# Results
\begin{prpn*}[Comparison [with brackets]]
\label{prpn-comparison}
Before.
\begin{equation}x = \begin{matrix}1&0\\0&1\end{matrix}\end{equation}
After.
\end{prpn*}
\begin{proof}First proof.\end{proof}
\begin{proofsketch}[Alternate route]Second proof.\end{proofsketch}
"""

    document = parse_nlab_document("balanced.md", source)

    statement = next(
        section for section in document.sections if section.kind == "statement"
    )
    proofs = [section for section in document.sections if section.kind == "proof"]
    equation = next(
        section for section in document.sections if section.kind == "equation"
    )
    assert statement.title == "Proposition (Comparison [with brackets])"
    assert statement.label == "prpn-comparison"
    assert statement.content == source[statement.start_offset : statement.end_offset]
    assert equation.content == source[equation.start_offset : equation.end_offset]
    assert [proof.title for proof in proofs] == ["Proof", "Alternate route"]
    assert statement.linked_section_keys == tuple(proof.key for proof in proofs)
    assert all(proof.linked_section_keys == (statement.key,) for proof in proofs)


def test_nlab_parser_ignores_comments_fences_and_malformed_environments() -> None:
    source = r"""% \begin{lemma}Commented.\end{lemma}
```tex
\begin{theorem}Fenced.\end{theorem}
```
\begin{remark}Unmatched.
\begin{proof}Orphan but balanced.\end{proof}
"""

    document = parse_nlab_document("conservative.md", source)

    assert not any(section.kind == "statement" for section in document.sections)
    proof = next(section for section in document.sections if section.kind == "proof")
    assert proof.linked_section_keys == ()


def test_nlab_heading_linking_stops_at_an_unrelated_heading() -> None:
    source = """## Results
###### Proposition
Claim.
###### Discussion
Interlude.
###### Proof
Too distant.
"""

    document = parse_nlab_document("barrier.md", source)

    statement = next(
        section for section in document.sections if section.kind == "statement"
    )
    proof = next(section for section in document.sections if section.kind == "proof")
    assert statement.linked_section_keys == ()
    assert proof.linked_section_keys == ()


def test_nlab_parser_reconciles_environment_statement_with_heading_proof() -> None:
    source = r"""## Results
###### Proposition
\begin{proposition}Environment-owned statement.\end{proposition}
###### Proof
Heading proof.
"""

    document = parse_nlab_document("mixed.md", source)

    statement = next(
        section for section in document.sections if section.kind == "statement"
    )
    proof = next(section for section in document.sections if section.kind == "proof")
    assert (
        len([section for section in document.sections if section.kind == "statement"])
        == 1
    )
    assert statement.start_offset == source.index("###### Proposition")
    assert statement.content.startswith("###### Proposition\n\\begin{proposition}")
    assert statement.linked_section_keys == (proof.key,)
    assert proof.linked_section_keys == (statement.key,)


def test_nlab_directive_label_links_an_explicit_proof() -> None:
    source = r"""+-- {: .num_theorem #classical}
###### Theorem
Every classical widget is blue.
=--

###### Proof of Theorem \ref{classical}
By inspection.
"""

    document = parse_nlab_document("directive.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )
    proof = next(section for section in document.sections if section.kind == "proof")

    assert statement.label == "classical"
    assert statement.linked_section_keys == (proof.key,)
    assert proof.linked_section_keys == (statement.key,)


def test_nlab_directive_label_does_not_cross_a_structural_parent() -> None:
    source = r"""## First
+-- {: .num_theorem #classical}
###### Theorem
Every classical widget is blue.
=--

## Second
###### Proof of Theorem \ref{classical}
By inspection.
"""

    document = parse_nlab_document("parents.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )
    proof = next(section for section in document.sections if section.kind == "proof")

    assert statement.label == "classical"
    assert statement.linked_section_keys == ()
    assert proof.linked_section_keys == ()


def test_nlab_explicit_proof_cannot_cross_an_intervening_statement() -> None:
    source = r"""###### Theorem
\label{a}A.

###### Lemma
\label{b}B.

###### Proof of Theorem \ref{a}
Proof of A.
"""

    document = parse_nlab_document("barrier.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]
    proof = next(section for section in document.sections if section.kind == "proof")

    assert [statement.label for statement in statements] == ["a", "b"]
    assert all(statement.linked_section_keys == () for statement in statements)
    assert proof.linked_section_keys == ()
    assert proof.diagnostics == ("noncontiguous_explicit_proof_owner",)


@pytest.mark.parametrize(
    "source",
    [
        r"""###### Theorem
\label{duplicate}First.
###### Lemma
\label{duplicate}Second.
###### Proof of Theorem \ref{duplicate}
Ambiguous.
""",
        r"""###### Theorem
Earlier.
###### Proof of Theorem \ref{missing}
Orphaned.
""",
        r"""###### Theorem
Earlier.
###### Proof of Theorem \ref{
Malformed.
""",
        r"""###### Theorem
Earlier.
###### Proof of Theorem \ref missing
Malformed.
""",
        r"""###### Proof of Theorem \ref{later}
Forward.
###### Theorem
\label{later}Later.
""",
    ],
)
def test_nlab_explicit_ambiguous_or_invalid_proofs_remain_unlinked(
    source: str,
) -> None:
    document = parse_nlab_document("conservative-explicit.md", source)
    proof = next(section for section in document.sections if section.kind == "proof")

    assert proof.linked_section_keys == ()
    assert proof.diagnostics == ("unlinked_explicit_proof_owner",)
    assert all(
        section.linked_section_keys == ()
        for section in document.sections
        if section.kind == "statement"
    )


def test_nlab_heading_does_not_absorb_a_later_different_statement_family() -> None:
    source = r"""## Context
###### Definition
Defined object.
=--
Intervening prose.
\begin{proposition}\label{later}Later claim.\end{proposition}
\begin{proof}Later proof.\end{proof}
"""

    document = parse_nlab_document("different-family.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]
    definition, proposition = statements
    proof = next(section for section in document.sections if section.kind == "proof")

    assert definition.title == "Definition"
    assert proposition.title == "Proposition"
    assert proposition.label == "later"
    assert definition.linked_section_keys == ()
    assert proposition.linked_section_keys == (proof.key,)
    assert proof.linked_section_keys == (proposition.key,)


def test_nlab_mixed_heading_and_environment_forms_have_one_fact_per_atom() -> None:
    source = r"""###### Proposition
Every widget is blue.

###### Proof
\begin{proof}
By inspection.
\end{proof}
"""

    document = parse_nlab_document("mixed.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]
    proofs = [section for section in document.sections if section.kind == "proof"]

    assert len(statements) == 1
    assert len(proofs) == 1
    assert proofs[0].content == source[proofs[0].start_offset : proofs[0].end_offset]
    assert "\\begin{proof}" in proofs[0].content
    assert statements[0].linked_section_keys == (proofs[0].key,)
    assert proofs[0].linked_section_keys == (statements[0].key,)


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
        "fixture-descent.tex",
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
    assert statement.label == "lemma-synthetic-presentation"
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


def test_stacks_parser_tags_heading_equation_and_item_as_stable_units() -> None:
    source = r"""\section{Tagged section}
\label{section-tagged}
Introduction.
\begin{lemma}
\label{lemma-tagged}
Statement before nested structure.
\begin{equation}
\label{equation-tagged}
x + y = z
\end{equation}
\begin{enumerate}
\item
\label{item-tagged}
First item.
\item Untagged item.
\end{enumerate}
\end{lemma}
\begin{proof}Linked proof.\end{proof}
"""

    document = parse_stacks_document(
        "tagged.tex",
        source,
        tags={
            "section-tagged": "ZA01",
            "lemma-tagged": "ZA02",
            "equation-tagged": "ZA03",
            "item-tagged": "ZA04",
        },
    )

    by_tag = {section.tag: section for section in document.sections if section.tag}
    assert set(by_tag) == {"ZA01", "ZA02", "ZA03", "ZA04"}
    assert by_tag["ZA01"].key == "tag:ZA01"
    assert by_tag["ZA01"].kind == "section"
    assert by_tag["ZA02"].kind == "tagged_statement"
    assert by_tag["ZA03"].kind == "tagged_equation"
    assert by_tag["ZA04"].kind == "tagged_item"
    assert "Untagged item" not in by_tag["ZA04"].content
    proof = next(section for section in document.sections if section.kind == "proof")
    assert by_tag["ZA02"].linked_section_keys == (proof.key,)
    assert proof.linked_section_keys == (by_tag["ZA02"].key,)


def test_stacks_parser_attaches_phantom_tag_and_recognizes_plural_remarks() -> None:
    source = r"""\title{Chapter}
\phantomsection
\label{section-phantom}
\section{Remarks}
\label{section-remarks}
\begin{remarks}
\label{remarks-useful}
Useful remarks.
\end{remarks}
"""

    document = parse_stacks_document(
        "chapter.tex",
        source,
        tags={
            "section-phantom": "ZB01",
            "section-remarks": "ZB02",
            "remarks-useful": "ZB03",
        },
    )

    by_tag = {section.tag: section for section in document.sections if section.tag}
    assert by_tag["ZB01"].kind == "lead"
    assert by_tag["ZB01"].key == "tag:ZB01"
    assert by_tag["ZB02"].kind == "section"
    assert by_tag["ZB03"].kind == "tagged_statement"


def test_stacks_item_does_not_claim_nested_equation_label() -> None:
    source = r"""\section{Nested equation}
\begin{enumerate}
\item Before equation.
\begin{equation}\label{equation-in-item}x=y\end{equation}
After equation.
\end{enumerate}
"""

    document = parse_stacks_document(
        "nested-equation.tex",
        source,
        tags={"equation-in-item": "ZB04"},
    )

    tagged = [section for section in document.sections if section.tag]
    assert [(section.tag, section.kind, section.key) for section in tagged] == [
        ("ZB04", "tagged_equation", "tag:ZB04")
    ]
    assert len({section.key for section in document.sections}) == len(document.sections)


def test_parser_dispatch_rejects_unadmitted_sources() -> None:
    assert parse_external_source_file("nlab", "page.md", "Lead.").source == "nlab"
    assert parse_external_source_file("stacks", "page.tex", "Text.").source == "stacks"
    with pytest.raises(ValueError, match="unsupported external source"):
        parse_external_source_file("wikipedia", "page", "Text.")
