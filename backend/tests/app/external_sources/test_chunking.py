from __future__ import annotations

from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import (
    ParsedExternalSourceDocument,
    ExternalSourceChunkingConfig,
    ExternalSourceSection,
)
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document


def test_chunker_combines_lead_with_first_child_and_short_child_siblings_only() -> None:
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

    assert len(chunks) == 2
    assert chunks[0].canonical_text == source[: source.index("# Unrelated")]
    assert len(chunks[0].represented_section_keys) == 4
    assert chunks[1].canonical_text.startswith("# Unrelated top level")
    assert chunks[1].represented_section_keys == (document.sections[-1].key,)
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


def test_chunker_does_not_merge_independently_useful_short_definition() -> None:
    source = "# Topic\nIntro.\n\n## Definition\nA widget is ...\n\n## Notes\nTiny.\n"
    document = parse_nlab_document("groups.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=100, soft_max_chars=500),
    )

    definition = next(
        chunk for chunk in chunks if "## Definition" in chunk.canonical_text
    )
    assert definition.represented_section_keys == (document.sections[2].key,)
    assert "## Notes" not in definition.canonical_text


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
    assert "".join(chunk.canonical_text for chunk in chunks) == source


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
    assert statement.represented_section_keys == (
        "tag:ZABC",
        "tag:ZABC:proof",
    )
    assert statement.is_oversized
    assert statement.diagnostics == ("oversized_statement_proof_atom",)
    assert "\\begin{lemma}" in statement.canonical_text
    assert "\\begin{proof}" in statement.canonical_text
    assert "math_to" in statement.search_text
    assert "le" in statement.search_text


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

    assert "".join(chunk.canonical_text for chunk in chunks) == source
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
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )

    assert "".join(chunk.canonical_text for chunk in chunks) == source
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
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )

    assert "".join(chunk.canonical_text for chunk in chunks) == source.rstrip()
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
    assert statement.represented_section_keys == tuple(
        section.key for section in document.sections[2:5]
    )
    assert "Proposition (comparison)" in statement.canonical_text
    assert "First proof" in statement.canonical_text
    assert "Second proof" in statement.canonical_text
    assert "Afterward" not in statement.canonical_text
    assert statement.is_oversized
    assert statement.diagnostics == ("oversized_statement_proof_atom",)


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


def test_chunker_keeps_nested_nlab_statement_without_a_proof_atomic() -> None:
    source = r"""# Result
\begin{proposition}Before.\begin{equation}x=y\end{equation}After.\end{proposition}
"""
    document = parse_nlab_document("nested-without-proof.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=10_000),
    )

    statement = next(chunk for chunk in chunks if chunk.kind == "statement")
    equation = next(
        section for section in document.sections if section.kind == "equation"
    )
    assert (
        statement.canonical_text
        == source[source.index(r"\begin{proposition}") :].rstrip()
    )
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
    rows = "".join(f"|row-{index}|{'x' * 24}|\n" for index in range(1, 9))
    source = f"# Data\nBefore.\n\n|Name|Value|\n|---|---|\n{rows}\nAfter.\n"
    document = parse_nlab_document("table.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=130),
    )

    table_chunks = [chunk for chunk in chunks if chunk.kind == "table"]
    assert len(table_chunks) > 1
    assert all(len(chunk.canonical_text) <= 130 for chunk in table_chunks)
    assert all(
        "|Name|Value|\n|---|---|\n" in chunk.model_text for chunk in table_chunks
    )
    assert table_chunks[0].model_text.startswith("Table rows 1-")
    assert "of 8.\n" in table_chunks[-1].model_text
    assert all(chunk.diagnostics == ("table_paginated",) for chunk in table_chunks)
    for index in range(1, 9):
        assert (
            sum(f"|row-{index}|" in chunk.canonical_text for chunk in table_chunks) == 1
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
    assert chunks[0].canonical_text == source
    assert "<svg" not in chunks[0].model_text
    assert "<path" not in chunks[0].model_text
    assert "Before." in chunks[0].canonical_text
    assert "After." in chunks[0].canonical_text
    assert chunks[0].diagnostics == ("svg_omitted",)


def test_chunker_reports_unsplittable_oversized_paragraph_without_hard_split() -> None:
    source = "# Atomic paragraph\n" + "continuously " * 40
    document = parse_nlab_document("atomic.md", source)

    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0, soft_max_chars=80),
    )

    assert len(chunks) == 1
    assert chunks[0].canonical_text == source
    assert chunks[0].is_oversized
    assert chunks[0].diagnostics == ("oversized_prose_no_admitted_boundary",)
