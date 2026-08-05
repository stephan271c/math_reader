from __future__ import annotations

import pytest

from doc_processing.tex_source.display_projection import (
    TexDisplayProjectionContextError,
    TexDisplayScopeWorkCounters,
    build_tex_statement_display_projections,
)
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    SourceGraph,
    SourceSegment,
    TexDocumentPosition,
    TexExtractionResult,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


def _fixture(
    raw_tex: str,
    *,
    prefix: str = "",
    mentions: tuple[TexReferenceMention, ...] = (),
    targets: tuple[TexReferenceTarget, ...] = (),
) -> tuple[TexStatement, TexExtractionResult, str, SourceGraph]:
    start = len(prefix)
    statement = TexStatement(
        tex_id="statement",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label=None,
        display_number="1",
        raw_tex=raw_tex,
        span=TexSourceSpan("paper.tex", start, start + len(raw_tex), 1, 1),
        source_order=0,
        document_position=TexDocumentPosition(0, start),
    )
    result = TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="hash",
        statements=(statement,),
        proof_candidates=(),
        reference_mentions=mentions,
        reference_targets=targets,
        aux=AuxCompilationResult(),
    )
    source = f"{prefix}{raw_tex}"
    graph = SourceGraph(
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="hash",
        source_segments=(SourceSegment("paper.tex", 0, len(source), 0, 0),),
    )
    return statement, result, source, graph


def _codes(projection: object) -> set[str]:
    return {item.code for item in projection.diagnostics}  # type: ignore[attr-defined]


def _project(
    statement: TexStatement,
    result: TexExtractionResult,
    *,
    source_texts: dict[str, str],
    source_graph: SourceGraph,
):
    assert statement in result.statements
    return build_tex_statement_display_projections(
        result,
        source_texts=source_texts,
        source_graph=source_graph,
    )[statement.tex_id]


def test_projects_prose_inline_math_display_math_and_source_only_commands() -> None:
    raw = (
        "A \\emph{finite} set\\hspace*{2em}$A \\subseteq X$ has size $n$. % source note\n"
        "\\label{thm:size}\\[|A| = n.\\]"
    )
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.diagnostics == ()
    assert projection.markdown == (
        "A finite set $A \\subseteq X$ has size $n$.\n\n$$\n|A| = n.\n$$"
    )


def test_projects_basic_lists_and_does_not_split_nested_list_items() -> None:
    raw = r"""Exactly one alternative holds:
\begin{enumerate}
\item[(a)] $x=0$;
\item $x>0$ and
\begin{itemize}
\item $x^2>0$.
\end{itemize}
\end{enumerate}"""
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == (
        "Exactly one alternative holds:\n\n(a) $x=0$;\n2. $x>0$ and\n\n  - $x^2>0$."
    )


def test_projects_the_supported_custom_enumerate_label_without_rewriting_it() -> None:
    raw = (
        r"\begin{enumerate}[label=(P\arabic*)]"
        r"\itemsep=0pt\item First case.\item Second case.\end{enumerate}"
    )
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == "(P1) First case.\n(P2) Second case."


def test_projects_equation_environment_as_markdown_display_math() -> None:
    raw = r"Then \begin{align}x &= y \\ z &= 2\end{align} follows."
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == (
        "Then\n\n$$\n"
        r"\begin{aligned}x &= y \\ z &= 2\end{aligned}"
        "\n$$\n\nfollows."
    )


def test_expands_only_active_zero_argument_macros() -> None:
    prefix = "\\newcommand{\\PB}{\\mathcal{P}_B}\n"
    raw = r"The signature is $\PB \colon M \to N$."
    statement, result, source, graph = _fixture(raw, prefix=prefix)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == r"The signature is $\mathcal{P}_B \colon M \to N$."
    assert projection.expanded_macros == ("PB",)


def test_resolves_macro_definitions_in_include_expansion_order() -> None:
    include = r"\input{defs}"
    root = f"{include}\nThe set $\\R$ is complete."
    raw = r"The set $\R$ is complete."
    start = root.index(raw)
    statement = TexStatement(
        tex_id="statement",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label=None,
        display_number="1",
        raw_tex=raw,
        span=TexSourceSpan("paper.tex", start, start + len(raw), 2, 2),
        source_order=0,
        document_position=TexDocumentPosition(1, start),
    )
    result = TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex", "defs.tex"),
        alternative_roots=(),
        source_tree_hash="multi-hash",
        statements=(statement,),
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(),
    )
    definitions = r"\newcommand{\R}{\mathbb{R}}"
    graph = SourceGraph(
        selected_root="paper.tex",
        reachable_files=("paper.tex", "defs.tex"),
        alternative_roots=(),
        source_tree_hash="multi-hash",
        source_segments=(
            SourceSegment("defs.tex", 0, len(definitions), 0, 0),
            SourceSegment("paper.tex", len(include), len(root), 1, 0),
        ),
    )

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": root, "defs.tex": definitions},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == r"The set $\mathbb{R}$ is complete."
    assert projection.expanded_macros == ("R",)


def test_prepares_include_ordered_definition_scope_once_for_all_statements() -> None:
    include = r"\input{defs}"
    first_raw = r"First value is \Foo."
    second_raw = r"Second value is \Foo."
    root = f"{include}\n{first_raw}\n{include}\n{second_raw}"
    first_start = root.index(first_raw)
    second_start = root.index(second_raw)
    definitions = r"\newcommand{\Foo}{active}"
    statements = (
        TexStatement(
            tex_id="first",
            canonical_type="theorem",
            environment_name="theorem",
            latex_label=None,
            display_number="1",
            raw_tex=first_raw,
            span=TexSourceSpan(
                "paper.tex",
                first_start,
                first_start + len(first_raw),
                2,
                2,
            ),
            source_order=0,
            document_position=TexDocumentPosition(1, first_start),
        ),
        TexStatement(
            tex_id="second",
            canonical_type="theorem",
            environment_name="theorem",
            latex_label=None,
            display_number="2",
            raw_tex=second_raw,
            span=TexSourceSpan(
                "paper.tex",
                second_start,
                second_start + len(second_raw),
                4,
                4,
            ),
            source_order=1,
            document_position=TexDocumentPosition(3, second_start, 0),
        ),
    )
    result = TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex", "defs.tex"),
        alternative_roots=(),
        source_tree_hash="multi-hash",
        statements=statements,
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(),
    )
    graph = SourceGraph(
        selected_root="paper.tex",
        reachable_files=("paper.tex", "defs.tex"),
        alternative_roots=(),
        source_tree_hash="multi-hash",
        source_segments=(
            SourceSegment("defs.tex", 0, len(definitions), 0, 0),
            SourceSegment(
                "paper.tex", len(include), root.index(include, len(include)), 1, 0
            ),
            SourceSegment("defs.tex", 0, len(definitions), 2, 1),
            SourceSegment(
                "paper.tex",
                root.index(include, len(include)) + len(include),
                len(root),
                3,
                0,
            ),
        ),
    )
    counters = TexDisplayScopeWorkCounters()

    projections = build_tex_statement_display_projections(
        result,
        source_texts={"paper.tex": root, "defs.tex": definitions},
        source_graph=graph,
        work_counters=counters,
    )

    assert projections["first"].status == "rendered"
    assert projections["first"].markdown == "First value is active."
    assert projections["second"].status == "best_effort"
    assert _codes(projections["second"]) == {"unsupported_command"}
    assert counters.scope_preparations == 1
    assert counters.definition_collection_scans == 1
    assert counters.source_structural_scans == 1
    assert counters.active_definition_queries == 2


def test_uses_graph_resolution_for_a_reference_before_projection() -> None:
    raw = r"By Theorem~\ref{other}, the claim follows."
    start = raw.index(r"\ref{other}")
    mention = TexReferenceMention(
        mention_id="mention",
        owner_kind="statement",
        owner_id="statement",
        raw_tex=r"\ref{other}",
        command="ref",
        labels=("other",),
        span=TexSourceSpan("paper.tex", start, start + len(r"\ref{other}"), 1, 1),
        resolution_status="linked",
        target_ids=("target",),
    )
    target = TexReferenceTarget(
        target_id="target",
        target_kind="label",
        latex_label="other",
        display_number="3.2",
    )
    statement, result, source, graph = _fixture(
        raw, mentions=(mention,), targets=(target,)
    )

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == "By Theorem 3.2, the claim follows."


def test_projects_plain_citations_only_when_all_markers_are_graph_resolved() -> None:
    raw = r"Use \cite{first,second}."
    command = r"\cite{first,second}"
    start = raw.index(command)
    span = TexSourceSpan("paper.tex", start, start + len(command), 1, 1)
    mentions = tuple(
        TexReferenceMention(
            mention_id=f"mention-{key}",
            owner_kind="statement",
            owner_id="statement",
            raw_tex=command,
            command="cite",
            labels=(key,),
            span=span,
            resolution_status="linked",
            target_ids=(f"target-{key}",),
            citation_items=(key,),
        )
        for key in ("first", "second")
    )
    targets = tuple(
        TexReferenceTarget(
            target_id=f"target-{key}",
            target_kind="bibliography",
            bibliography_key=key,
            citation_marker=marker,
        )
        for key, marker in (("first", "4"), ("second", "9"))
    )
    statement, result, source, graph = _fixture(raw, mentions=mentions, targets=targets)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == "Use [4, 9]."


def test_retains_an_unresolved_reference_without_abstaining_the_whole_projection() -> (
    None
):
    raw = r"Use \eqref{missing}."
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == "Use [unresolved equation reference: missing]."


def test_best_effort_uses_canonical_scanner_for_all_single_reference_commands() -> None:
    raw = (
        r"Use \vref{v}, \pageref{page}, \cpageref{cp}, and \nameref{name}. "
        r"\unknowncommand"
    )
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "best_effort"
    assert projection.markdown is not None
    for command in ("vref", "pageref", "cpageref", "nameref"):
        assert rf"\{command}" not in projection.markdown
    assert projection.markdown.count("[unresolved reference:") == 4


def test_projects_common_presentation_commands_and_quote_blocks() -> None:
    raw = (
        r"\begin{quote}For $x \in \langle A\rangle$,"
        r"\qquad $\boxed{x \xrightarrow{f} y \longmapsto z"
        r" \qquad a \circ b \bigvee c \bullet d}$.\end{quote}"
    )
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == (
        r"For $x \in \langle A\rangle$, "
        r"$\boxed{x \xrightarrow{f} y \longmapsto z"
        r" \qquad a \circ b \bigvee c \bullet d}$."
    )


def test_retains_unresolved_citation_key_and_preserves_escaped_brackets() -> None:
    raw = r"Compare \cite[see][p. 2]{source} and \[the bounded case."
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == (
        "Compare [unresolved citation: source] and [the bounded case."
    )


def test_best_effort_preserves_alignment_wrappers_and_drops_list_layout() -> None:
    prefix = r"\newcommand{\pair}[2]{(#1,#2)}" "\n"
    raw = (
        r"\begin{enumerate}[itemsep=0pt]"
        r"\item The relation is "
        r"\begin{align}x &= \pair{a}{b} \\ y &= 2\end{align}"
        r"\end{enumerate}"
    )
    statement, result, source, graph = _fixture(raw, prefix=prefix)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "best_effort"
    assert "itemsep=0pt" not in projection.markdown
    assert r"\begin{aligned}" in projection.markdown
    assert r"\end{aligned}" in projection.markdown


def test_projects_bounded_top_level_math_environments() -> None:
    raw = r"\begin{pmatrix}a & b \\ c & d\end{pmatrix}"
    statement, result, source, graph = _fixture(raw)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "rendered"
    assert projection.markdown == (
        "$$\n"
        r"\begin{pmatrix}a & b \\ c & d\end{pmatrix}"
        "\n$$"
    )


def test_best_effort_retains_used_parameterized_or_recursive_macros() -> None:
    parameterized_prefix = "\\newcommand{\\pair}[2]{(#1,#2)}\n"
    raw = r"Let $\pair{x}{y}$ be fixed."
    statement, result, source, graph = _fixture(raw, prefix=parameterized_prefix)

    parameterized = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert parameterized.status == "best_effort"
    assert "complex_macro" in _codes(parameterized)

    malformed_prefix = r"\newcommand{\badzero}{#1}" "\n"
    malformed_raw = r"Let $\badzero$ hold."
    statement, result, source, graph = _fixture(malformed_raw, prefix=malformed_prefix)

    malformed = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert malformed.status == "best_effort"
    assert "complex_macro" in _codes(malformed)

    recursive_prefix = "\\newcommand{\\loopmacro}{\\loopmacro}\n"
    recursive_raw = r"Let $\loopmacro$ hold."
    statement, result, source, graph = _fixture(recursive_raw, prefix=recursive_prefix)

    recursive = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert recursive.status == "best_effort"
    assert "recursive_macro" in _codes(recursive)


def test_best_effort_retains_macros_with_ambiguous_activation_semantics() -> None:
    prefixes = (
        r"{\newcommand{\Foo}{grouped}}" "\n",
        r"\providecommand{\Foo}{provided}" "\n",
        r"\newcommand{\Foo}{first}\renewcommand{\Foo}{second}" "\n",
        r"\iftrue\newcommand{\Foo}{yes}\fi" "\n",
    )

    for prefix in prefixes:
        raw = r"Value is \Foo."
        statement, result, source, graph = _fixture(raw, prefix=prefix)

        projection = _project(
            statement,
            result,
            source_texts={"paper.tex": source},
            source_graph=graph,
        )

        assert projection.status == "best_effort"
        assert _codes(projection) == {"unsupported_command"}


def test_best_effort_retains_macros_defined_inside_local_scope() -> None:
    prefixes = (
        r"\begin{center}\def\Foo{environment}\end{center}" "\n",
        r"$x \def\Foo{math} y$" "\n",
    )

    for prefix in prefixes:
        raw = r"Value is \Foo."
        statement, result, source, graph = _fixture(raw, prefix=prefix)

        projection = _project(
            statement,
            result,
            source_texts={"paper.tex": source},
            source_graph=graph,
        )

        assert projection.status == "best_effort"
        assert _codes(projection) == {"unsupported_command"}


def test_best_effort_retains_text_after_macro_expansion_limit() -> None:
    names = tuple(
        f"M{chr(65 + index // 26)}{chr(65 + index % 26)}" for index in range(40)
    )
    definitions = "".join(
        rf"\newcommand{{\{name}}}{{\{names[index + 1]}}}\n"
        for index, name in enumerate(names[:-1])
    )
    prefix = definitions + rf"\newcommand{{\{names[-1]}}}{{done}}\n"
    raw = rf"Value is \{names[0]}."
    statement, result, source, graph = _fixture(raw, prefix=prefix)

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert projection.status == "best_effort"
    assert _codes(projection) == {"macro_expansion_limit"}


def test_best_effort_retains_unknown_commands_and_environment_bodies() -> None:
    unknown_raw = r"Let $x \mysteryrel y$."
    statement, result, source, graph = _fixture(unknown_raw)

    unknown = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert unknown.status == "best_effort"
    assert _codes(unknown) == {"unsupported_command"}

    for environment in ("table", "figure", "tikzpicture"):
        raw = rf"Before. \begin{{{environment}}}opaque\end{{{environment}}} After."
        statement, result, source, graph = _fixture(raw)

        projection = _project(
            statement,
            result,
            source_texts={"paper.tex": source},
            source_graph=graph,
        )

        assert projection.status == "best_effort"
        assert "unsupported_environment" in _codes(projection)


@pytest.mark.parametrize(
    ("raw", "diagnostic", "expected_markdown"),
    [
        (
            r"Let $x \mysteryrel y$.",
            "unsupported_command",
            r"Let $x \mysteryrel y$.",
        ),
        (
            r"Before. \begin{eqnarray}x &= y\end{eqnarray} After.",
            "unsupported_environment",
            "Before.\nx &= y\n After.",
        ),
        (
            r"Let $x=\begin{cases}y\end{matrix}$.",
            "malformed_environment",
            r"Let $x=\begin{cases}y\end{matrix}$.",
        ),
    ],
    ids=("unsupported-command", "unsupported-environment", "malformed-environment"),
)
def test_best_effort_failure_inventory_is_deterministic_and_source_visible(
    raw: str,
    diagnostic: str,
    expected_markdown: str,
) -> None:
    statement, result, source, graph = _fixture(raw)

    first = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )
    second = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert first == second
    assert first.status == "best_effort"
    assert first.markdown == expected_markdown
    assert diagnostic in _codes(first)


def test_best_effort_retains_unsupported_or_malformed_math_environments() -> None:
    for environment in ("alignat", "eqnarray"):
        raw = rf"\begin{{{environment}}}x &= y\end{{{environment}}}"
        statement, result, source, graph = _fixture(raw)

        projection = _project(
            statement,
            result,
            source_texts={"paper.tex": source},
            source_graph=graph,
        )

        assert projection.status == "best_effort"
        assert _codes(projection) == {"unsupported_environment"}

    raw = r"Let $x=\begin{cases}y\end{matrix}$."
    statement, result, source, graph = _fixture(raw)
    malformed = _project(
        statement,
        result,
        source_texts={"paper.tex": source},
        source_graph=graph,
    )

    assert malformed.status == "best_effort"
    assert _codes(malformed) == {"malformed_environment"}


def test_environment_checks_preserve_tex_case_and_boundary_syntax() -> None:
    cases = (
        (r"\begin{Equation}x=y\end{Equation}", "unsupported_environment"),
        (r"\BEGIN{equation}x=y\END{equation}", "malformed_environment"),
        (
            r"Let $x=\begin {tikzpicture}bad\end {tikzpicture}$.",
            "unsupported_environment",
        ),
        (
            r"Let $x=\begin {matrix}y\end {cases}$.",
            "malformed_environment",
        ),
        (r"Let $x=\begin matrix y$.", "malformed_environment"),
        (r"Let $x=\end matrix$.", "malformed_environment"),
        (r"Let $x=\begin[bad]$.", "malformed_environment"),
    )

    for raw, reason in cases:
        statement, result, source, graph = _fixture(raw)
        projection = _project(
            statement,
            result,
            source_texts={"paper.tex": source},
            source_graph=graph,
        )

        assert projection.status == "best_effort"
        assert _codes(projection) == {reason}


def test_best_effort_retains_malformed_text_or_list_content() -> None:
    cases = (
        "Value {is malformed.",
        r"\begin{enumerate}Lost preamble. \item Kept.\end{enumerate}",
    )

    for raw in cases:
        statement, result, source, graph = _fixture(raw)
        projection = _project(
            statement,
            result,
            source_texts={"paper.tex": source},
            source_graph=graph,
        )

        assert projection.status == "best_effort"
        assert _codes(projection) & {"malformed_group", "malformed_list"}


def test_best_effort_uses_statement_text_if_supplied_source_span_disagrees() -> None:
    statement, result, _, graph = _fixture("Canonical body.")

    projection = _project(
        statement,
        result,
        source_texts={"paper.tex": "Different body."},
        source_graph=graph,
    )

    assert projection.status == "best_effort"
    assert _codes(projection) == {"source_span_mismatch"}


def test_fails_fast_if_result_and_source_graph_identities_disagree() -> None:
    _, result, source, graph = _fixture("Canonical body.")
    mismatched_graph = SourceGraph(
        selected_root=graph.selected_root,
        reachable_files=graph.reachable_files,
        alternative_roots=graph.alternative_roots,
        source_tree_hash="different-hash",
        source_segments=graph.source_segments,
    )

    with pytest.raises(TexDisplayProjectionContextError, match="identities disagree"):
        build_tex_statement_display_projections(
            result,
            source_texts={"paper.tex": source},
            source_graph=mismatched_graph,
        )
