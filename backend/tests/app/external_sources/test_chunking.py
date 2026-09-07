from __future__ import annotations

import pytest

from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import (
    ParsedExternalSourceDocument,
    ExternalSourceChunkingConfig,
    ExternalSourceReference,
    ExternalSourceSection,
    ExternalSourceSearchChunk,
)
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.wikipedia_sync import wikipedia_article_to_document
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    resolve_document_links,
)


@pytest.mark.parametrize("terminal_bytes", ["\n", "\r\n", "\n \t\n"])
def test_last_passage_preserves_terminal_source_bytes(terminal_bytes: str) -> None:
    source = "First paragraph.\n\nFinal paragraph." + terminal_bytes
    document = parse_nlab_document("terminal.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=20),
    )

    assert len(chunks) == 2
    assert chunks[-1].end_offset == len(source)
    assert chunks[-1].canonical_text == "Final paragraph." + terminal_bytes
    assert chunks[-1].model_text == chunks[-1].canonical_text


def _assert_source_coverage(
    source: str, chunks: tuple[ExternalSourceSearchChunk, ...]
) -> None:
    """Allow trimmed whitespace while covering every nonblank character once."""

    cursor = 0
    for chunk in chunks:
        assert cursor <= chunk.start_offset < chunk.end_offset <= len(source)
        assert not source[cursor : chunk.start_offset].strip()
        assert chunk.canonical_text == source[chunk.start_offset : chunk.end_offset]
        cursor = chunk.end_offset
    assert not source[cursor:].strip()


def _assert_represented_sections(
    document: ParsedExternalSourceDocument,
    chunks: tuple[ExternalSourceSearchChunk, ...],
) -> None:
    for chunk in chunks:
        assert chunk.represented_section_keys == tuple(
            section.key
            for section in document.sections
            if document.markdown[
                max(chunk.start_offset, section.start_offset) : min(
                    chunk.end_offset, section.end_offset
                )
            ].strip()
            and section.start_offset < chunk.end_offset
            and chunk.start_offset < section.end_offset
        )


def test_chunker_combines_short_sections_across_heading_levels() -> None:
    source = (
        "Short lead.\n\n"
        "# First\n"
        "Short intro.\n\n"
        "## Child one\n"
        "One.\n\n"
        "## Child two\n"
        "Two.\n"
        "# Unrelated top level\n"
        "Separate.\n"
    )
    document = parse_nlab_document("short.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=200, soft_max_chars=500),
    )

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()
    assert chunks[0].kind == "passage"
    assert chunks[0].heading_path == ()
    _assert_source_coverage(source, chunks)
    _assert_represented_sections(document, chunks)
    assert all(
        term in chunks[0].search_text
        for term in ("short lead", "first", "child one", "child two")
    )


def test_combined_chunk_identity_hashes_oversized_structural_key() -> None:
    markdown = "First.\nSecond.\n"
    sections = tuple(
        ExternalSourceSection(
            key=f"heading:{character * 700}",
            kind="section",
            title=character,
            heading_path=(character,),
            parent_key="root",
            ordinal=index,
            start_offset=start,
            end_offset=end,
            content=markdown[start:end],
        )
        for index, (character, start, end) in enumerate(
            (("a", 0, 7), ("b", 7, len(markdown)))
        )
    )
    document = ParsedExternalSourceDocument(
        source="nlab",
        source_key="long-keys",
        title="Long keys",
        canonical_url="https://example.invalid/long-keys",
        raw_source=markdown,
        markdown=markdown,
        sections=sections,
    )

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=100, soft_max_chars=1_000),
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_key.startswith("sections:sha256:")
    assert len(chunks[0].chunk_key) < 1024
    assert (
        build_external_source_chunks(
            document,
            config=ExternalSourceChunkingConfig(
                soft_min_chars=100, soft_max_chars=1_000
            ),
        )[0].chunk_key
        == chunks[0].chunk_key
    )


def test_chunker_combines_short_definition_with_adjacent_prose() -> None:
    source = "# Topic\nIntro.\n\n## Definition\nA widget is ...\n\n## Notes\nTiny.\n"
    document = parse_nlab_document("widgets.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=100, soft_max_chars=500),
    )

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()
    assert chunks[0].kind == "passage"
    _assert_represented_sections(document, chunks)


def test_whole_file_environment_has_one_canonical_chunk() -> None:
    sources = (
        r"\begin{proposition}\label{claim}Claim.\end{proposition}",
        r"\begin{proof}Argument.\end{proof}",
        r"\begin{equation}\label{identity}x=x\end{equation}",
    )

    for source in sources:
        document = parse_nlab_document("whole-file-environment.md", source)
        chunks = build_external_source_chunks(document)
        semantic_keys = {
            section.key for section in document.sections if section.kind != "lead"
        }

        assert len(chunks) == 1
        assert chunks[0].canonical_text == source.lstrip()
        assert semantic_keys <= set(chunks[0].represented_section_keys)


def test_chunker_splits_at_safe_paragraphs_without_splitting_display_math() -> None:
    display = "$$\n" + "x + y = z " * 12 + "\n$$"
    source = (
        "# Long\n"
        + "First paragraph sentence. " * 4
        + "\n\n"
        + display
        + "\n\n"
        + "Final paragraph sentence. " * 4
        + "\n"
    )
    document = parse_nlab_document("long.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=100),
    )

    assert len(chunks) >= 3
    display_chunks = [chunk for chunk in chunks if "x + y = z" in chunk.canonical_text]
    assert len(display_chunks) == 1
    assert display in display_chunks[0].canonical_text
    assert display_chunks[0].is_oversized
    assert (
        "oversized_conservatively_protected_environment"
        in display_chunks[0].diagnostics
    )
    _assert_source_coverage(source, chunks)


def test_chunker_keeps_linked_statement_and_proof_in_one_atomic_chunk() -> None:
    statement_body = "A mathematical statement with $x \\to y$. " * 8
    proof_body = "A proof using $\\alpha \\leq \\beta$. " * 8
    source = (
        "\\section{Result}\n"
        "\\begin{lemma}\\label{long-lemma}" + statement_body + "\\end{lemma}\n"
        "\\begin{proof}" + proof_body + "\\end{proof}\n"
    )
    document = parse_stacks_document("result.tex", source, tags={"long-lemma": "ZABC"})

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=100, soft_max_chars=120),
    )

    assert len(chunks) == 2
    statement = next(chunk for chunk in chunks if chunk.kind == "tagged_statement")
    assert {"tag:ZABC", "tag:ZABC:proof"} <= set(statement.represented_section_keys)
    _assert_represented_sections(document, chunks)
    assert statement.is_oversized
    assert statement.diagnostics == ("oversized_statement_proof_atom",)
    assert "\\begin{lemma}" in statement.canonical_text
    assert "\\begin{proof}" in statement.canonical_text
    assert "math_to" in statement.search_text
    assert "le" in statement.search_text


def test_chunker_projects_legacy_stacks_font_declarations_without_code_blocks() -> None:
    source = (
        r"\section{Zeta fixture divisor interaction}"
        "\n"
        r"\label{section-zeta-fixture-divisor}"
        "\n"
        r"Call $i^*\alpha$ the {\it zeta transform} of fixture $\alpha$."
    )
    document = parse_stacks_document(
        "fixture-spaces-chow.tex",
        source,
        tags={"section-zeta-fixture-divisor": "ZER0"},
    )

    chunks = build_external_source_chunks(document)

    preview = next(
        chunk for chunk in chunks if "zeta transform" in chunk.canonical_text
    )
    assert "the *zeta transform* of fixture" in preview.display_markdown
    assert "```" not in preview.display_markdown
    assert preview.canonical_text in source


def test_chunker_partitions_stacks_heading_text_without_duplicate_tag_content() -> None:
    source = (
        "Lead.\n"
        "\\section{A}\nBefore.\n"
        "\\begin{definition}\\label{d}Body.\\end{definition}\n"
        "After.\n"
    )
    document = parse_stacks_document("a.tex", source, tags={"d": "ZDEF"})

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )

    _assert_source_coverage(source, chunks)
    assert sum("Body." in chunk.canonical_text for chunk in chunks) == 1


def test_chunker_partitions_nested_tagged_equation_and_item_without_duplication() -> (
    None
):
    source = r"""\section{Nested}
\label{section-nested}
\begin{lemma}
\label{lemma-nested}
Before.
\begin{equation}\label{equation-nested}x=y\end{equation}
\begin{enumerate}
\item\label{item-nested}First.
\item Second.
\end{enumerate}
After.
\end{lemma}"""
    document = parse_stacks_document(
        "nested.tex",
        source,
        tags={
            "section-nested": "ZC01",
            "lemma-nested": "ZC02",
            "equation-nested": "ZC03",
            "item-nested": "ZC04",
        },
    )

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    _assert_source_coverage(source, chunks)
    represented = {key for chunk in chunks for key in chunk.represented_section_keys}
    assert {"tag:ZC01", "tag:ZC02", "tag:ZC03", "tag:ZC04"} <= represented
    statement = next(chunk for chunk in chunks if chunk.kind == "tagged_statement")
    assert {"tag:ZC02", "tag:ZC03", "tag:ZC04"} <= set(
        statement.represented_section_keys
    )
    assert source[source.index("\\begin{lemma}") :] == statement.canonical_text


def test_chunker_keeps_nested_statement_structure_with_linked_proof_atomic() -> None:
    source = r"""\section{Nested}
\label{section-nested}
\begin{lemma}
\label{lemma-nested}
Before.
\begin{equation}\label{equation-nested}x=y\end{equation}
After.
\end{lemma}
\begin{proof}Linked proof.\end{proof}
"""
    document = parse_stacks_document(
        "nested-proof.tex",
        source,
        tags={
            "section-nested": "ZC01",
            "lemma-nested": "ZC02",
            "equation-nested": "ZC03",
        },
    )

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    _assert_source_coverage(source, chunks)
    statement = next(chunk for chunk in chunks if chunk.kind == "tagged_statement")
    assert {
        "tag:ZC02",
        "tag:ZC03",
        "tag:ZC02:proof",
    } <= set(statement.represented_section_keys)
    assert "\\begin{lemma}" in statement.canonical_text
    assert "\\begin{equation}" in statement.canonical_text
    assert "Linked proof" in statement.canonical_text


def test_chunker_keeps_nlab_statement_and_consecutive_proofs_atomic() -> None:
    source = """## Results
###### Proposition (comparison)
A and B agree.
###### Proof
First proof.
###### Proof sketch
Second proof.
###### Remark
Afterward.
"""
    document = parse_nlab_document("proofs.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    statement = next(chunk for chunk in chunks if chunk.kind == "statement")
    assert {section.key for section in document.sections[2:5]} <= set(
        statement.represented_section_keys
    )
    _assert_represented_sections(document, chunks)
    assert "Proposition (comparison)" in statement.canonical_text
    assert "First proof" in statement.canonical_text
    assert "Second proof" in statement.canonical_text
    assert "Afterward" not in statement.canonical_text
    assert statement.is_oversized
    assert statement.diagnostics == ("oversized_statement_proof_atom",)


def test_nlab_consecutive_directive_chunks_cover_every_nonblank_character_once() -> (
    None
):
    source = """+-- {: .num_theorem #first}
###### Theorem
Claim.
=--

+-- {: .proof}
###### Proof
Proof.
=--

Transition.

+-- {: .num_example #second}
###### Example
Example.
=--
"""

    chunks = build_external_source_chunks(
        parse_nlab_document("directive-coverage.md", source),
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )

    _assert_source_coverage(source, chunks)
    assert sum(chunk.canonical_text.count("+--") for chunk in chunks) == 3
    assert sum(chunk.canonical_text.count("=--") for chunk in chunks) == 3


def test_nested_nlab_semantic_wrappers_have_one_canonical_display_stream() -> None:
    source = """+-- {: .proof}
###### Proof
Opening.
+-- {: .num_claim #nested}
###### Claim
Nested claim.
=--
+-- {: .proof}
###### Proof
Nested proof.
=--
Outer conclusion.
=--
"""

    document = parse_nlab_document("nested-wrapper-coverage.md", source)
    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )

    _assert_source_coverage(source, chunks)
    assert sum(chunk.canonical_text.count("Nested claim.") for chunk in chunks) == 1
    assert sum(chunk.canonical_text.count("Outer conclusion.") for chunk in chunks) == 1
    represented = {key for chunk in chunks for key in chunk.represented_section_keys}
    assert {
        section.key
        for section in document.sections
        if section.kind in {"statement", "proof"}
    } <= represented


def test_chunker_keeps_nlab_environment_statement_and_proofs_atomic() -> None:
    source = r"""# Result
\begin{proposition}[Comparison]
\label{comparison}
Statement with \begin{equation}x=y\end{equation}.
\end{proposition}
\begin{proof}First proof.\end{proof}
\begin{proofvariant}Second proof.\end{proofvariant}
After.
"""
    document = parse_nlab_document("environment.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=100),
    )

    statement = next(chunk for chunk in chunks if chunk.kind == "statement")
    assert "\\begin{proposition}" in statement.canonical_text
    assert "\\begin{equation}" in statement.canonical_text
    assert "First proof" in statement.canonical_text
    assert "Second proof" in statement.canonical_text
    assert "After." not in statement.canonical_text
    assert statement.diagnostics == ("oversized_statement_proof_atom",)
    represented = set(statement.represented_section_keys)
    assert {
        section.key
        for section in document.sections
        if section.kind in {"statement", "equation", "proof"}
    } <= represented


def test_chunker_keeps_mixed_heading_and_environment_proof_in_one_atom() -> None:
    source = r"""###### Proposition
Every widget is blue.

###### Proof
\begin{proof}
By inspection.
\end{proof}
"""

    chunks = build_external_source_chunks(parse_nlab_document("mixed.md", source))

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()
    assert chunks[0].represented_section_keys == (
        "heading:proposition",
        "heading:proposition:proof",
    )


def test_generic_statement_wrapper_has_one_canonical_statement_key() -> None:
    source = r"""###### Statement
\begin{proposition}\label{claim}Claim.\end{proposition}
"""
    document = parse_nlab_document("generic-statement.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )
    statement = next(
        section for section in document.sections if section.kind == "statement"
    )

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()
    assert chunks[0].represented_section_keys == (statement.key,)


def test_statement_and_proof_chunk_retains_the_complete_wrapper_span() -> None:
    source = r"""###### Statement and Proof
\begin{theorem}\label{claim}Claim.\end{theorem}
\begin{proof}Argument.\end{proof}
Concluding context.
"""

    chunks = build_external_source_chunks(
        parse_nlab_document("statement-and-proof.md", source),
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()
    assert "Concluding context." in chunks[0].model_text


def test_ambiguous_generic_statement_containers_partition_source_once() -> None:
    sources = (
        r"""###### Statement
\begin{proposition}\label{first}First body.\end{proposition}
\begin{proposition}\label{second}Second body.\end{proposition}
""",
        r"""###### Statement
Introductory prose.
\begin{lemma}\label{inner}Only body.\end{lemma}
""",
    )

    for source in sources:
        chunks = build_external_source_chunks(
            parse_nlab_document("ambiguous-statement.md", source),
            config=ExternalSourceChunkingConfig(
                soft_min_chars=0,
                soft_max_chars=10_000,
            ),
        )

        _assert_source_coverage(source, chunks)
        for body in ("First body.", "Second body.", "Only body."):
            if body in source:
                assert sum(chunk.model_text.count(body) for chunk in chunks) == 1


def test_reconciled_explicit_proof_does_not_join_intervening_statement_atom() -> None:
    source = r"""###### Theorem
\label{a}A.

###### Lemma
\label{b}B.

###### Proof
\begin{proof}[Proof of Theorem \ref{a}]
Proof of A.
\end{proof}
"""

    chunks = build_external_source_chunks(
        parse_nlab_document("explicit-inner-proof.md", source),
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    lemma_chunk = next(
        chunk for chunk in chunks if "\\label{b}" in chunk.canonical_text
    )
    proof_chunk = next(
        chunk for chunk in chunks if "\\begin{proof}" in chunk.canonical_text
    )
    assert lemma_chunk is not proof_chunk
    assert "Proof of A." not in lemma_chunk.canonical_text
    assert "noncontiguous_explicit_proof_owner" in proof_chunk.diagnostics
    assert all(
        chunk.canonical_text == source[chunk.start_offset : chunk.end_offset]
        for chunk in chunks
    )


def test_chunker_does_not_absorb_statement_crossed_by_explicit_proof() -> None:
    source = r"""###### Theorem
\label{a}A.

###### Lemma
\label{b}B.

###### Proof of Theorem \ref{a}
Proof of A.
"""

    document = parse_nlab_document("barrier.md", source)
    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=40),
    )
    represented = {
        key: chunk.canonical_text
        for chunk in chunks
        for key in chunk.represented_section_keys
    }

    assert "heading:lemma" in represented
    assert "Proof of A" not in represented["heading:theorem"]
    assert sum(chunk.canonical_text.count("B.") for chunk in chunks) == 1
    proof_chunk = next(
        chunk for chunk in chunks if "Proof of A" in chunk.canonical_text
    )
    proof = next(section for section in document.sections if section.kind == "proof")
    assert proof.key in proof_chunk.represented_section_keys
    _assert_represented_sections(document, chunks)
    assert "noncontiguous_explicit_proof_owner" in proof_chunk.diagnostics
    _assert_source_coverage(source, chunks)
    assert all(
        chunk.canonical_text == source[chunk.start_offset : chunk.end_offset]
        for chunk in chunks
    )


def test_chunker_keeps_nested_nlab_statement_without_a_proof_atomic() -> None:
    source = r"""# Result
\begin{proposition}Before.\begin{equation}x=y\end{equation}After.\end{proposition}
"""
    document = parse_nlab_document("nested-without-proof.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    statement = next(chunk for chunk in chunks if chunk.kind == "statement")
    equation = next(
        section for section in document.sections if section.kind == "equation"
    )
    assert statement.canonical_text == source[source.index(r"\begin{proposition}") :]
    assert equation.key in statement.represented_section_keys
    assert sum(r"\begin{equation}" in chunk.canonical_text for chunk in chunks) == 1


def test_chunker_reports_semantic_and_unmatched_oversize_precisely() -> None:
    example = parse_nlab_document(
        "example.md",
        "###### Example\n" + ("Useful example. " * 30),
    )
    example_chunks = build_external_source_chunks(
        example,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )
    assert example_chunks[0].diagnostics == ("oversized_semantic_section",)

    unmatched = parse_nlab_document(
        "unmatched.md",
        "Prose.\n\n\\begin{mystery}\n" + ("protected " * 30),
    )
    unmatched_chunks = build_external_source_chunks(
        unmatched,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )
    assert any(
        chunk.diagnostics == ("oversized_unmatched_environment",)
        for chunk in unmatched_chunks
    )


def test_chunker_paginates_large_markdown_table_with_headers_and_row_ranges() -> None:
    linked_rows = {
        2: "[[Header target|repeated header ref]]",
        4: "[[Row target|row ref]]",
    }
    rows = "".join(
        f"|row-{index}|{linked_rows.get(index, 'x' * 30)}|\n" for index in range(1, 9)
    )
    header = (
        "|[documentation](https://example.test/header/path)|"
        "[[Header target|header ref]]|\n|---|---|\n"
    )
    source = f"# Data\nBefore.\n\n{header}{rows}\nAfter.\n"
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Header target",
        title="Header target",
        source_key="pages/header/content.md",
    )
    catalog.add(
        source="nlab",
        lookup="Row target",
        title="Row target",
        source_key="pages/row/content.md",
    )
    document = resolve_document_links(
        parse_nlab_document("table.md", source),
        catalog,
    )

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=180),
    )

    table_chunks = [chunk for chunk in chunks if chunk.kind == "table"]
    assert len(table_chunks) > 1
    assert document.markdown == source
    assert "https://example.test/header/path" in document.markdown
    assert all(len(chunk.canonical_text) <= 180 for chunk in table_chunks)
    assert all(
        chunk.canonical_text == source[chunk.start_offset : chunk.end_offset]
        for chunk in table_chunks
    )
    assert all(header not in chunk.canonical_text for chunk in table_chunks)
    assert all("documentation" in chunk.model_text for chunk in table_chunks)
    assert all(
        "https://example.test/header/path" not in chunk.model_text
        for chunk in table_chunks
    )
    assert all(
        "header ref (reference: Header target)" in chunk.model_text
        for chunk in table_chunks
    )
    assert all(
        "[[Header target|header ref]]" not in chunk.model_text for chunk in table_chunks
    )
    assert all("|---|---|\n|row-" in chunk.display_markdown for chunk in table_chunks)
    assert all("|---|---||row-" not in chunk.display_markdown for chunk in table_chunks)
    assert table_chunks[0].model_text.startswith("Table rows 1-")
    assert "of 8.\n" in table_chunks[-1].model_text
    assert all(chunk.diagnostics == ("table_paginated",) for chunk in table_chunks)
    for index in range(1, 9):
        assert (
            sum(f"|row-{index}|" in chunk.canonical_text for chunk in table_chunks) == 1
        )

    header_reference = ExternalSourceReference(
        source="nlab",
        article="pages/header/content.md",
        title="Header target",
    )
    row_reference = ExternalSourceReference(
        source="nlab",
        article="pages/row/content.md",
        title="Row target",
    )
    row_link_chunks = [
        chunk
        for chunk in table_chunks
        if "[[Row target|row ref]]" in chunk.canonical_text
    ]
    assert len(row_link_chunks) == 1
    assert "row ref (reference: Row target)" in row_link_chunks[0].model_text
    assert row_link_chunks[0].references == (header_reference, row_reference)
    assert all(
        chunk.references == (header_reference,)
        for chunk in table_chunks
        if chunk is not row_link_chunks[0]
    )


def test_chunker_keeps_one_oversized_table_row_intact() -> None:
    source = "|Name|Value|\n|---|---|\n|only|" + ("x" * 200) + "|\n"
    document = parse_nlab_document("wide-row.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    assert len(chunks) == 1
    assert chunks[0].kind == "table"
    assert chunks[0].is_oversized
    assert chunks[0].diagnostics == ("table_paginated", "oversized_table_row")
    assert "Table rows 1-1 of 1." in chunks[0].model_text
    assert "|Name|Value|" in chunks[0].model_text
    assert chunks[0].canonical_text == source[source.index("|only|") :]


def test_chunker_omits_svg_markup_without_changing_authoritative_source() -> None:
    svg = '<svg width="100"><path d="M 0 0 L 1 1"/></svg>'
    source = f"Before.\n\n{svg}\n\nAfter.\n"
    document = parse_nlab_document("diagram.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=100),
    )

    assert document.raw_source == source
    assert document.markdown == source
    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()
    assert "<svg" not in chunks[0].model_text
    assert "<path" not in chunks[0].model_text
    assert "Before." in chunks[0].canonical_text
    assert "After." in chunks[0].canonical_text
    assert chunks[0].diagnostics == ("svg_omitted",)


def test_chunker_skips_svg_only_candidate_after_splitting() -> None:
    svg = '<svg width="100">' + '<path d="M 0 0 L 1 1"/>' * 20 + "</svg>"
    source = f"{svg}\n\ncategory: svg\n"
    document = parse_nlab_document("diagram.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=100),
    )

    assert chunks == ()


def test_chunker_returns_no_search_chunks_for_nlab_category_metadata_only() -> None:
    document = parse_nlab_document(
        "metadata.md",
        "\ncategory: empty\ncategory: svg\n",
    )

    chunks = build_external_source_chunks(document)

    assert chunks == ()


def test_chunker_skips_nlab_include_only_candidate_with_no_display_projection() -> None:
    document = parse_nlab_document(
        "include.md",
        "[[!include zeta fixture target -- section]]",
    )

    chunks = build_external_source_chunks(document)

    assert chunks == ()


def test_display_only_omission_reserves_first_same_base_chunk_ordinal() -> None:
    source = (
        "[[!include target -- section]]\n\n"
        "Visible alpha paragraph.\n\n"
        "Visible beta paragraph.\n"
    )
    document = parse_nlab_document("include-first.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=30),
    )

    assert [chunk.chunk_key for chunk in chunks] == ["lead:part:2", "lead:part:3"]
    assert [chunk.model_text for chunk in chunks] == [
        "Visible alpha paragraph.",
        "Visible beta paragraph.\n",
    ]
    assert [(chunk.start_offset, chunk.end_offset) for chunk in chunks] == [
        (
            source.index("Visible alpha"),
            source.index("Visible alpha") + len("Visible alpha paragraph."),
        ),
        (source.index("Visible beta"), len(source)),
    ]


def test_display_only_omission_reserves_middle_same_base_chunk_ordinal() -> None:
    source = (
        "Visible alpha paragraph.\n\n"
        "[[!include target -- section]]\n\n"
        "Visible beta paragraph.\n"
    )
    document = parse_nlab_document("include-middle.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=30),
    )

    assert [chunk.chunk_key for chunk in chunks] == ["lead", "lead:part:3"]
    assert [chunk.model_text for chunk in chunks] == [
        "Visible alpha paragraph.",
        "Visible beta paragraph.\n",
    ]
    assert [(chunk.start_offset, chunk.end_offset) for chunk in chunks] == [
        (0, len("Visible alpha paragraph.")),
        (source.index("Visible beta"), len(source)),
    ]


def test_chunker_preserves_short_meaningful_nlab_content() -> None:
    source = "the gauge on a [[Zähler fixture manifold]]\n\ncategory: geometry\n"
    document = parse_nlab_document("zahler-fixture-metric.md", source)

    chunks = build_external_source_chunks(document)

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()


def test_chunker_returns_no_search_chunks_for_svg_only_document() -> None:
    source = '<svg width="100"><path d="M 0 0 L 1 1"/></svg>\n'
    document = parse_nlab_document("diagram.md", source)

    chunks = build_external_source_chunks(document)

    assert chunks == ()


def test_chunker_builds_display_from_same_resolved_span_without_changing_model() -> (
    None
):
    source = "# Result\nSee [[Target|the result]] and \\(x+y\\).\n"
    document = parse_nlab_document("source.md", source, title="Source")
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Target",
        title="Target",
        source_key="pages/target/content.md",
    )
    resolved = resolve_document_links(document, catalog)

    [chunk] = build_external_source_chunks(resolved)

    assert chunk.canonical_text == source.lstrip()
    assert (
        chunk.model_text
        == "# Result\nSee the result (reference: Target) and \\(x+y\\).\n"
    )
    assert (
        "[the result](https://ncatlab.org/nlab/show/Target)" in chunk.display_markdown
    )
    assert "$x+y$" in chunk.display_markdown


def test_chunker_reports_unsplittable_oversized_paragraph_without_hard_split() -> None:
    source = "# Atomic paragraph\n" + "continuously " * 40
    document = parse_nlab_document("atomic.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source.lstrip()
    assert chunks[0].is_oversized
    assert chunks[0].diagnostics == ("oversized_prose_no_admitted_boundary",)


def test_short_statements_linked_proofs_definition_and_prose_share_a_passage() -> None:
    source = r"""\section{Results}
An introduction.
\begin{lemma}\label{first}First assertion.\end{lemma}
\begin{proof}First argument.\end{proof}
Some context.
\begin{definition}\label{definition}A useful definition.\end{definition}
\begin{lemma}\label{second}Second assertion.\end{lemma}
\begin{proof}Second argument.\end{proof}
Concluding prose.
"""
    document = parse_stacks_document(
        "short-results.tex",
        source,
        tags={"first": "ZA01", "definition": "ZA02", "second": "ZA03"},
    )
    chunks = build_external_source_chunks(document)

    assert len(chunks) == 1
    assert chunks[0].kind == "passage"
    assert {
        "tag:ZA01",
        "tag:ZA01:proof",
        "tag:ZA02",
        "tag:ZA03",
        "tag:ZA03:proof",
    } <= set(chunks[0].represented_section_keys)
    assert not chunks[0].is_oversized
    assert chunks[0].diagnostics == ()
    _assert_source_coverage(source, chunks)
    _assert_represented_sections(document, chunks)
    assert build_external_source_chunks(document) == chunks


def test_wikipedia_sections_combine_with_exact_blank_separators() -> None:
    document = wikipedia_article_to_document(
        "Zeta_widget_(fixture)",
        "Zeta widget",
        "<p>A zeta widget is a fixture structure.</p>"
        "<h2>Definition</h2><p>A fixture set with an operation.</p>"
        "<h2>Examples</h2><p>The zeta samples under composition.</p>",
    )
    assert len(document.sections) == 3
    assert all(
        document.markdown[left.end_offset : right.start_offset].isspace()
        for left, right in zip(document.sections, document.sections[1:])
    )

    chunks = build_external_source_chunks(document)

    assert len(chunks) == 1
    assert chunks[0].canonical_text == document.markdown.strip()
    assert chunks[0].kind == "passage"
    _assert_source_coverage(document.markdown, chunks)
    _assert_represented_sections(document, chunks)


def test_heading_boundary_is_preferred_to_later_paragraph_boundary() -> None:
    first = "# First\n" + "First topic. " * 5
    second = "# Second\n" + "Second topic. " * 3
    source = first + "\n\n" + second + "\n\n" + "More context. " * 6
    document = parse_nlab_document("heading-preference.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=150),
    )

    assert chunks[0].canonical_text == first.strip()
    assert chunks[1].canonical_text.startswith("# Second")
    _assert_source_coverage(source, chunks)


def test_stacks_document_environment_allows_chapter_to_split() -> None:
    source = (
        "\\begin{document}\n"
        "\\section{First}\n" + "First topic. " * 8 + "\n\n"
        "\\section{Second}\n" + "Second topic. " * 8 + "\n"
        "\\end{document}\n"
    )
    document = parse_stacks_document("chapter.tex", source, tags={})

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=150),
    )

    assert len(chunks) > 1
    assert not any(
        "First topic." in chunk.canonical_text
        and "Second topic." in chunk.canonical_text
        for chunk in chunks
    )
    _assert_source_coverage(source, chunks)
    _assert_represented_sections(document, chunks)


def test_code_display_math_and_nlab_wrapper_remain_intact_when_splitting() -> None:
    protected_blocks = (
        "```text\n" + "First line.\n\nSecond line.\n" * 5 + "```",
        "\\[\n" + "x = y\n\n" * 20 + "\\]",
        "+-- {: .proof}\n###### Proof\n" + "Argument.\n\n" * 15 + "=--",
    )
    for protected in protected_blocks:
        source = "Introductory prose.\n\n" + protected + "\n\nFinal prose.\n"
        document = parse_nlab_document("protected-block.md", source)
        chunks = build_external_source_chunks(
            document,
            config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
        )

        assert sum(protected in chunk.canonical_text for chunk in chunks) == 1
        protected_chunk = next(
            chunk for chunk in chunks if protected in chunk.canonical_text
        )
        assert protected_chunk.is_oversized
        _assert_source_coverage(source, chunks)
        _assert_represented_sections(document, chunks)


def test_planning_does_not_bridge_nonblank_source_omitted_between_units() -> None:
    source = "First passage.\n\nDeliberately omitted.\n\nSecond passage."
    first_end = len("First passage.")
    second_start = source.index("Second passage.")
    document = ParsedExternalSourceDocument(
        source="wikipedia",
        source_key="Omitted_content",
        title="Omitted content",
        canonical_url="https://en.wikipedia.org/wiki/Omitted_content",
        raw_source=source,
        markdown=source,
        sections=tuple(
            ExternalSourceSection(
                key=f"section:{index}",
                kind="section",
                title=f"Passage {index}",
                heading_path=(),
                parent_key=None,
                ordinal=index,
                start_offset=start,
                end_offset=end,
                content=source[start:end],
            )
            for index, (start, end) in enumerate(
                ((0, first_end), (second_start, len(source)))
            )
        ),
    )

    chunks = build_external_source_chunks(document)

    assert [chunk.canonical_text for chunk in chunks] == [
        "First passage.",
        "Second passage.",
    ]
    assert [(chunk.start_offset, chunk.end_offset) for chunk in chunks] == [
        (0, first_end),
        (second_start, len(source)),
    ]
    _assert_represented_sections(document, chunks)


def test_combined_passage_projects_references_from_every_statement() -> None:
    source = (
        "# Results\n"
        "###### Lemma\nSee [[First target|first result]].\n\n"
        "###### Proposition\nSee [[Second target|second result]].\n"
    )
    document = parse_nlab_document("combined-links.md", source)
    catalog = ExternalSourceReferenceCatalog()
    for target in ("First target", "Second target"):
        catalog.add(
            source="nlab",
            lookup=target,
            title=target,
            source_key=f"pages/{target}/content.md",
        )
    document = resolve_document_links(document, catalog)

    chunks = build_external_source_chunks(document)

    assert len(chunks) == 1
    assert chunks[0].kind == "passage"
    assert tuple(reference.title for reference in chunks[0].references) == (
        "First target",
        "Second target",
    )
    assert "first result (reference: First target)" in chunks[0].model_text
    assert "second result (reference: Second target)" in chunks[0].model_text
    assert "https://ncatlab.org/nlab/show/First+target" in chunks[0].display_markdown
    assert "https://ncatlab.org/nlab/show/Second+target" in chunks[0].display_markdown
    _assert_source_coverage(source, chunks)
    _assert_represented_sections(document, chunks)


def test_mixed_tail_keeps_search_context_from_headings_outside_its_span() -> None:
    source = (
        "# Rare lineage\n"
        + "Initial discussion. " * 7
        + "\n\n"
        + "Trailing explanation. " * 3
        + "\n\n# Other topic\nShort conclusion.\n"
    )
    document = parse_nlab_document("inherited-context.md", source, title="Context")

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=100, soft_max_chars=180),
    )

    tail = next(
        chunk for chunk in chunks if "Trailing explanation." in chunk.canonical_text
    )
    assert "# Rare lineage" not in tail.canonical_text
    assert "# Other topic" in tail.canonical_text
    assert tail.kind == "passage"
    assert tail.heading_path == ()
    assert "rare lineage" in tail.search_text
    assert "other topic" in tail.search_text
    _assert_source_coverage(source, chunks)
    _assert_represented_sections(document, chunks)


def test_combined_stacks_passage_keeps_source_commands_and_projects_display() -> None:
    source = r"""\begin{document}
\section{Result}
\begin{lemma}A useful assertion.\end{lemma}
\input{chapter-footer}
\bibliography{chapter-references}
\bibliographystyle{alpha}
\end{document}
"""
    document = parse_stacks_document("framing.tex", source, tags={})

    chunks = build_external_source_chunks(document)

    assert len(chunks) == 1
    assert chunks[0].kind == "passage"
    assert chunks[0].canonical_text == source.lstrip()
    assert chunks[0].model_text == source.lstrip()
    assert "A useful assertion." in chunks[0].display_markdown
    for command in (
        "input",
        "bibliography",
        "bibliographystyle",
        "begin{document}",
        "end{document}",
    ):
        assert "\\" + command not in chunks[0].display_markdown
    assert "chapter-footer" not in chunks[0].display_markdown
    assert "chapter-references" not in chunks[0].display_markdown
    _assert_source_coverage(source, chunks)
    _assert_represented_sections(document, chunks)
