from __future__ import annotations

import pytest

from app.external_sources.catalog import (
    identity_projection_catalog_identities,
    reference_identity_projection,
)
from app.external_sources.parsing import (
    discover_external_source_identities,
    parse_nlab_document,
    parse_external_source_file,
    parse_stacks_document,
)


@pytest.mark.parametrize(
    ("source_key", "title", "source", "aliases"),
    [
        (
            "pages/identity/content.md",
            "Identity page",
            """```markdown
# Fenced heading
!redirect [[Fenced alias]]
```
+-- {: .num_theorem #outer}
###### Theorem
Claim.
+-- {: .proof}
###### Proof
Proof body.
=--
=--
!redirect [[Former name#ignored-fragment]]
""",
            ("Former name",),
        ),
        (
            "pages/duplicates/content.md",
            "  Normalized   page  ",
            """# Repeated
First.
# Repeated
Second.
+-- {: .un_definition #stable}
###### Definition
Body.
=--
+-- {: .num_theorem #unterminated}
Literal unsupported wrapper.
""",
            (),
        ),
    ],
)
def test_nlab_lightweight_identity_discovery_matches_full_parse(
    source_key: str, title: str, source: str, aliases: tuple[str, ...]
) -> None:
    projection = discover_external_source_identities(
        "nlab", source_key, source, title=title
    )
    parsed = parse_nlab_document(source_key, source, title=title)

    assert identity_projection_catalog_identities(projection) == (
        reference_identity_projection(parsed)
    )
    assert not hasattr(projection, "raw_source")
    assert not hasattr(projection, "link_occurrences")
    assert all(not hasattr(section, "content") for section in projection.sections)
    assert projection.nlab_aliases == aliases


def test_stacks_manifest_identity_discovery_matches_full_parse() -> None:
    source = r"""\section{Fixture schemes}\label{lemma-separated}
\begin{lemma}\label{lemma-other}Other.\end{lemma}
"""
    tags = {
        "fixture-schemes-lemma-separated": "Z1AB",
        "lemma-separated": "Z1AB",
        "fixture-schemes-lemma-other": "Z2CD",
        "lemma-other": "Z2CD",
    }
    projection = discover_external_source_identities(
        "stacks", "fixture-schemes.tex", stacks_tags=tags
    )
    parsed = parse_stacks_document("fixture-schemes.tex", source, tags=tags)

    assert identity_projection_catalog_identities(projection) == (
        reference_identity_projection(parsed)
    )


def test_stacks_manifest_identity_does_not_interpret_unsupported_source_structure() -> (
    None
):
    source = "Standalone source-visible label: \\label{lemma-hidden}.\n"
    tags = {
        "fixture-schemes-lemma-hidden": "Z1AB",
        "lemma-hidden": "Z1AB",
    }

    projection = discover_external_source_identities(
        "stacks", "fixture-schemes.tex", stacks_tags=tags
    )
    parsed = parse_stacks_document("fixture-schemes.tex", source, tags=tags)

    assert identity_projection_catalog_identities(projection) == (
        reference_identity_projection(parsed)
    )
    assert parsed.markdown == source
    assert not any(section.tag == "Z1AB" for section in parsed.sections)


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


def test_nlab_directive_opener_belongs_to_its_exact_semantic_span() -> None:
    source = (
        "Before.\n\n+-- {: .num_remark #note}\n###### Remark\nBounded.\n=--\nAfter.\n"
    )
    document = parse_nlab_document("directive-span.md", source)
    remark = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert remark.start_offset == source.index("+--")
    assert remark.end_offset == source.index("After.")
    assert remark.content == "+-- {: .num_remark #note}\n###### Remark\nBounded.\n=--\n"
    assert source[remark.start_offset : remark.end_offset] == remark.content
    assert (
        next(
            section for section in document.sections if section.kind == "passage"
        ).content
        == "After.\n"
    )


def test_nlab_numbered_directive_owns_identity_when_display_title_differs() -> None:
    source = (
        "+-- {: .num_remark #DR}\n###### Description\nInvented body.\n=--\n"
        "See [reductions](#DR).\n"
    )

    document = parse_nlab_document("description.md", source, title="Synthetic page")
    section = next(item for item in document.sections if item.label == "DR")

    assert section.title == "Description"
    assert section.content.startswith("+-- {: .num_remark #DR}")
    assert document.link_occurrences[0].fragment == "DR"


@pytest.mark.parametrize("indent", ["", " ", "  ", "   "])
def test_nlab_semantic_heading_and_closer_admit_markdown_indentation(
    indent: str,
) -> None:
    source = (
        f"{indent}+-- {{: .num_theorem #bounded}}\n"
        f"{indent}###### Theorem\n"
        "Claim.\n"
        f"{indent}=--\n"
        "Transition.\n"
    )

    document = parse_nlab_document("indented.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert statement.label == "bounded"
    assert statement.content == source[: source.index("Transition.")]
    assert "Transition." not in statement.content


def test_nlab_wrapper_heading_and_closer_indentation_need_not_match() -> None:
    source = " +-- {: .num_theorem #bounded}\n###### Theorem\nClaim.\n   =--\n"

    statement = next(
        section
        for section in parse_nlab_document("mixed-indent.md", source).sections
        if section.kind == "statement"
    )

    assert statement.content == source


def test_nlab_heading_indented_beyond_markdown_bound_is_literal() -> None:
    source = "    ###### Theorem\nLiteral text.\n"

    document = parse_nlab_document("too-indented.md", source)

    assert [section.kind for section in document.sections] == ["lead"]
    assert document.sections[0].content == source


def test_nlab_proof_wrapper_owns_closer_without_absorbing_transition() -> None:
    source = """+-- {: .num_theorem #claim}
###### Theorem
Claim.
=--

+-- {: .proof}
###### Proof
Proof body.
  =--
Transition.
"""

    document = parse_nlab_document("proof-wrapper.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )
    proof = next(section for section in document.sections if section.kind == "proof")

    assert proof.content.startswith("+-- {: .proof}\n###### Proof")
    assert proof.content.endswith("  =--\n")
    assert "Transition." not in proof.content
    assert statement.linked_section_keys == (proof.key,)
    assert proof.linked_section_keys == (statement.key,)


def test_nlab_consecutive_directive_blocks_preserve_every_boundary_once() -> None:
    source = """+-- {: .num_theorem #first}
###### Theorem
Claim.
=--

+-- {: .proof}
###### Proof
Proof.
=--

+-- {: .num_example #second}
###### Example
Example.
=--

+-- {: .num_remark #third}
###### Remark
Remark.
=--
"""

    document = parse_nlab_document("consecutive.md", source)
    semantic = [
        section
        for section in document.sections
        if section.kind in {"statement", "proof"}
    ]

    assert [section.content.count("+--") for section in semantic] == [1, 1, 1, 1]
    assert [section.content.count("=--") for section in semantic] == [1, 1, 1, 1]
    assert [section.content.splitlines()[0] for section in semantic] == [
        "+-- {: .num_theorem #first}",
        "+-- {: .proof}",
        "+-- {: .num_example #second}",
        "+-- {: .num_remark #third}",
    ]


def test_nlab_directives_do_not_associate_across_content_or_fences() -> None:
    source = """+-- {: .num_theorem #detached}
Intervening prose.
###### Theorem
Ordinary heading.

```markdown
+-- {: .num_theorem #literal}
###### Theorem
=--
```
"""

    document = parse_nlab_document("detached.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert statement.label is None
    assert statement.content.startswith("###### Theorem")
    assert "+-- {: .num_theorem #detached}" in document.sections[0].content
    assert "+-- {: .num_theorem #literal}" in statement.content


def test_nlab_unmatched_directive_stays_source_visible() -> None:
    source = "+-- {: .num_theorem #open}\n###### Theorem\nUnclosed.\n"

    document = parse_nlab_document("unmatched.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert statement.content == "###### Theorem\nUnclosed.\n"
    assert statement.label is None
    assert document.sections[0].content == "+-- {: .num_theorem #open}\n"


def test_nlab_nested_directives_preserve_the_complete_outer_span() -> None:
    source = """+-- {: .num_example #outer}
###### Example
Opening.
+-- {: .num_enum}
=--
+-- {: .num_enum}
=--
Outer conclusion.
=--
After.
"""

    example = next(
        section
        for section in parse_nlab_document("nested-directives.md", source).sections
        if section.kind == "statement"
    )

    assert example.label == "outer"
    assert example.content == source[: source.index("After.")]
    assert example.content.endswith("Outer conclusion.\n=--\n")


def test_nlab_nested_semantic_heading_keeps_exact_parent_and_child_spans() -> None:
    source = """+-- {: .num_defn #outer}
###### Definition
Opening.
+--{: .num_prop #inner}
###### Proposition
Nested claim.
=--
Outer conclusion.
=--
After.
"""

    document = parse_nlab_document("nested-semantic.md", source)
    outer, child = [
        section for section in document.sections if section.kind == "statement"
    ]

    assert outer.content == source[: source.index("After.")]
    assert (
        child.content
        == source[source.index("+--{: .num_prop") : source.index("Outer conclusion.")]
    )
    assert child.parent_key == outer.key
    assert child.heading_path == ("Definition", "Proposition")


def test_nlab_proof_wrapper_is_not_clipped_by_a_nested_query() -> None:
    source = """+-- {: .proof}
###### Proof
Opening.
+-- {: .query}
Question.
=--
Proof conclusion.
=--
After.
"""

    proof = next(
        section
        for section in parse_nlab_document("nested-query.md", source).sections
        if section.kind == "proof"
    )

    assert proof.content == source[: source.index("After.")]
    assert proof.content.endswith("Proof conclusion.\n=--\n")


@pytest.mark.parametrize(
    "directive_class",
    [
        "un_defn",
        "un_def",
        "un_definition",
        "un_prop",
        "un_proposition",
        "un_theorem",
        "un_theo",
        "un_thm",
        "un_lemma",
        "un_lem",
        "un_remark",
        "un_rem",
        "un_example",
        "un_note",
        "un_cor",
        "un_corllary",
        "un_corolary",
        "un_corollary",
        "un_conjecture",
        "un_proof",
    ],
)
def test_nlab_unnumbered_semantic_family_owns_its_matched_span(
    directive_class: str,
) -> None:
    source = f"+--{{: .{directive_class}}}\n###### Remark\nBody.\n=--\nAfter.\n"

    statement = next(
        section
        for section in parse_nlab_document("unnumbered.md", source).sections
        if section.kind == "statement"
    )

    assert statement.content == source[: source.index("After.")]


def test_nlab_unnumbered_wrapper_preserves_only_a_source_authored_bare_id() -> None:
    source = """+-- {: .un_defn #stable}
###### Definition
First.
=--
+-- {: .un_defn}
###### Definition
Second.
=--
"""

    statements = [
        section
        for section in parse_nlab_document("unnumbered-ids.md", source).sections
        if section.kind == "statement"
    ]

    assert [statement.label for statement in statements] == ["stable", None]


def test_nlab_unmatched_nested_pair_declines_outer_wrapper_ownership() -> None:
    source = """+-- {: .num_theorem #outer}
###### Theorem
Opening.
+-- {: .query}
Nested text.
=--
"""

    document = parse_nlab_document("unmatched-nested.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert statement.label is None
    assert statement.content.startswith("###### Theorem")
    assert document.sections[0].content == "+-- {: .num_theorem #outer}\n"


def test_nlab_directive_pairing_ignores_a_fenced_fake_closer() -> None:
    source = """+-- {: .proof}
###### Proof
```text
=--
```
Proof conclusion.
=--
After.
"""

    proof = next(
        section
        for section in parse_nlab_document("fenced-closer.md", source).sections
        if section.kind == "proof"
    )

    assert proof.content == source[: source.index("After.")]
    assert proof.content.count("=--") == 2


def test_nlab_construction_and_proof_owns_an_observed_proof_wrapper() -> None:
    source = """+-- {: .proof}
###### Construction and Proof
Combined argument.
=--
After.
"""

    proof = next(
        section
        for section in parse_nlab_document("construction-proof.md", source).sections
        if section.kind == "proof"
    )

    assert proof.content == source[: source.index("After.")]


def test_nlab_directive_owned_heading_reconciles_one_inner_environment() -> None:
    source = r"""+-- {: .num_theorem #outer}
###### Theorem
\begin{theorem}\label{inner}Claim.\end{theorem}
=--
"""

    document = parse_nlab_document("directive-environment.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]

    assert len(statements) == 1
    assert statements[0].content == source
    assert statements[0].label == "outer"


def test_nlab_directive_identity_must_be_a_bare_numbered_attribute() -> None:
    source = """+-- {: .num_theorem title="#fake"}
###### Theorem
Claim.
=--
"""

    document = parse_nlab_document("directive-attributes.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert statement.label is None


def test_nlab_proof_wrapper_does_not_own_a_nonproof_heading() -> None:
    source = """+-- {: .proof}
###### Remark
Literal mismatch.
=--
"""

    document = parse_nlab_document("mismatched-wrapper.md", source)
    remark = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert remark.content.startswith("###### Remark")
    assert "+-- {: .proof}" in document.sections[0].content


def test_nlab_unmatched_closer_remains_in_canonical_heading_content() -> None:
    source = "###### Remark\nBody.\n=--\n"

    document = parse_nlab_document("unmatched-closer.md", source)
    remark = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert remark.content == source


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
    assert proofs[0].explicit_proof_owner_labels is None


@pytest.mark.parametrize(
    "environment_name", ["proposition", "theorem", "lemma", "definition"]
)
def test_nlab_generic_statement_reconciles_one_immediate_statement_environment(
    environment_name: str,
) -> None:
    source = (
        "###### Statement\n"
        f"\\begin{{{environment_name}}}\\label{{inner-label}}Claim."
        f"\\end{{{environment_name}}}\n"
    )

    document = parse_nlab_document("generic-statement.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]

    assert len(statements) == 1
    assert statements[0].title == "Statement"
    assert statements[0].label == "inner-label"
    assert statements[0].content == source


def test_nlab_statement_and_proof_reconciles_statement_but_preserves_proof() -> None:
    source = r"""###### Statement and Proof
\begin{theorem}\label{claim}Claim.\end{theorem}
\begin{proof}Argument.\end{proof}
"""

    document = parse_nlab_document("statement-and-proof.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]
    proofs = [section for section in document.sections if section.kind == "proof"]

    assert len(statements) == 1
    assert len(proofs) == 1
    assert statements[0].content == source
    assert statements[0].label == "claim"
    assert statements[0].linked_section_keys == (proofs[0].key,)
    assert proofs[0].linked_section_keys == (statements[0].key,)


def test_nlab_generic_statement_with_multiple_environments_stays_structural() -> None:
    source = r"""###### Statement
\begin{proposition}\label{first}First.\end{proposition}
\begin{proposition}\label{second}Second.\end{proposition}
"""

    document = parse_nlab_document("multiple-statement-environments.md", source)
    heading = next(
        section for section in document.sections if section.kind == "section"
    )
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]

    assert heading.title == "Statement"
    assert [statement.label for statement in statements] == ["first", "second"]


def test_nlab_generic_statement_with_a_real_preamble_stays_structural() -> None:
    source = r"""###### Statement
Introductory prose.
\begin{lemma}\label{inner}Claim.\end{lemma}
"""

    document = parse_nlab_document("statement-preamble.md", source)
    heading = next(
        section for section in document.sections if section.kind == "section"
    )
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert heading.content == source
    assert statement.label == "inner"
    assert statement.content == r"\begin{lemma}\label{inner}Claim.\end{lemma}"


def test_nlab_named_heading_keeps_a_different_statement_family_child() -> None:
    source = r"""###### Proposition
\begin{definition}\label{inner}Defined object.\end{definition}
"""

    document = parse_nlab_document("named-family-mismatch.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]

    assert [statement.title for statement in statements] == [
        "Proposition",
        "Definition",
    ]
    assert statements[0].label is None
    assert statements[1].label == "inner"


def test_nlab_named_heading_with_multiple_statement_families_stays_structural() -> None:
    source = r"""###### Definition
\begin{definition}\label{first}Defined object.\end{definition}
\begin{theorem}\label{second}Derived claim.\end{theorem}
"""

    document = parse_nlab_document("named-multi-family.md", source)
    heading = next(
        section for section in document.sections if section.kind == "section"
    )
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]

    assert heading.title == "Definition"
    assert heading.content == source
    assert [statement.title for statement in statements] == ["Definition", "Theorem"]
    assert [statement.label for statement in statements] == ["first", "second"]


def test_nlab_reconciled_proof_preserves_explicit_noncontiguous_owner() -> None:
    source = r"""###### Theorem
\label{a}A.

###### Lemma
\label{b}B.

###### Proof
\begin{proof}[Proof of Theorem \ref{a}]
Proof of A.
\end{proof}
"""

    document = parse_nlab_document("explicit-inner-proof.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]
    proofs = [section for section in document.sections if section.kind == "proof"]

    assert len(proofs) == 1
    assert proofs[0].content.startswith("###### Proof")
    assert proofs[0].explicit_proof_owner_labels == ("a",)
    assert proofs[0].linked_section_keys == ()
    assert proofs[0].diagnostics == ("noncontiguous_explicit_proof_owner",)
    assert all(statement.linked_section_keys == () for statement in statements)


def test_nlab_metadata_anchor_allows_one_statement_environment_owner() -> None:
    source = r"""###### Theorem
{#SyntheticAnchor}
\begin{theorem}\label{inner}Claim.\end{theorem}
"""

    document = parse_nlab_document("anchored-environment.md", source)
    statements = [
        section for section in document.sections if section.kind == "statement"
    ]

    assert len(statements) == 1
    assert statements[0].content == source
    assert statements[0].label == "inner"


def test_nlab_semantic_preamble_keeps_heading_structural_and_environment_canonical() -> (
    None
):
    source = r"""###### Proof
This paragraph introduces a separate argument.
\begin{proof}Formal body.\end{proof}
"""

    document = parse_nlab_document("proof-preamble.md", source)
    heading = next(
        section for section in document.sections if section.kind == "section"
    )
    proof = next(section for section in document.sections if section.kind == "proof")

    assert heading.content == source
    assert proof.content == r"\begin{proof}Formal body.\end{proof}"
    assert (
        heading.start_offset
        < proof.start_offset
        < proof.end_offset
        <= heading.end_offset
    )


def test_nlab_multiple_same_family_environments_do_not_promote_heading() -> None:
    source = r"""###### Proof
\begin{proof}First.\end{proof}
\begin{proof}Second.\end{proof}
"""

    document = parse_nlab_document("multiple-proofs.md", source)
    heading = next(
        section for section in document.sections if section.kind == "section"
    )
    proofs = [section for section in document.sections if section.kind == "proof"]

    assert heading.content == source
    assert len(proofs) == 2
    assert proofs[0].end_offset <= proofs[1].start_offset


def test_nlab_reconciled_malformed_explicit_proof_never_uses_adjacency() -> None:
    source = r"""###### Theorem
\label{nearby}Claim.

###### Proof
\begin{proof}[Proof of Theorem \ref{]
Malformed owner.
\end{proof}
"""

    document = parse_nlab_document("malformed-inner-proof.md", source)
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )
    proof = next(section for section in document.sections if section.kind == "proof")

    assert proof.explicit_proof_owner_labels == ()
    assert proof.linked_section_keys == ()
    assert proof.diagnostics == ("unlinked_explicit_proof_owner",)
    assert statement.linked_section_keys == ()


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
