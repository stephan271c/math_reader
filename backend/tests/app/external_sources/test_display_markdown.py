from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import models as _db_models  # noqa: F401 - registers ORM relationships
from app.external_sources.contracts import (
    EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
    ExternalSourceLinkOccurrence,
    ExternalSourceReference,
)
from app.external_sources.display_markdown import (
    EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION,
    _markdown_code_spans,
    _markdown_inline_code_spans,
    render_external_source_display_markdown,
)
from app.external_sources.errors import (
    ExternalSourceInvariantError,
)
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
)
from app.external_sources.read_limits import EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
from app.external_sources.references import (
    extract_nlab_link_occurrences,
    extract_stacks_link_occurrences,
)
from app.external_sources.service import (
    EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS,
    _bounded_display_markdown,
    _bounded_search_display_markdown,
    _line_window_character_span,
    _markdown_fence_spans,
    _markdown_math_spans,
    _markdown_protected_spans,
    _render_fetch_display_markdown,
)


def _resolved(
    occurrence: ExternalSourceLinkOccurrence,
    *,
    source: str,
    article: str,
    title: str,
    section_key: str | None = None,
) -> ExternalSourceLinkOccurrence:
    return replace(
        occurrence,
        resolution_status="resolved",
        target=ExternalSourceReference(
            source=source,  # type: ignore[arg-type]
            article=article,
            title=title,
            section_key=section_key,
        ),
    )


def test_stacks_renders_structure_balanced_groups_lists_references_and_math() -> None:
    source = r"""\documentclass{book}
\section{A \textbf{nested {title}}}
\begin{theorem}[Useful result]
For \(x + \unknown{x}\), see \ref{target-lemma}.
\begin{proof}
\begin{enumerate}
\item First
\item[Step {two}] Then \emph{finish}.
\end{enumerate}
\end{proof}
\end{theorem}
\[y = x^2\]
\begin{align}a &= b \\ c &= d\end{align}
"""
    occurrence = _resolved(
        extract_stacks_link_occurrences(source)[0],
        source="stacks",
        article="fixture-algebra.tex",
        title="Algebra Lemmas",
        section_key="tag:Z0AA",
    )

    rendered = render_external_source_display_markdown(
        "stacks", source, 0, (occurrence,)
    )

    assert "## A **nested {title}**" in rendered
    assert "**Theorem.** (Useful result)" in rendered
    assert "**Proof.**" in rendered
    assert "1. First" in rendered
    assert "- **Step {two}:** Then *finish*." in rendered
    assert "[Algebra Lemmas](https://stacks.math.columbia.edu/tag/Z0AA)" in rendered
    assert r"$x + \unknown{x}$" in rendered
    assert "$$\ny = x^2\n$$" in rendered
    assert r"\begin{aligned}a &= b \\ c &= d\end{aligned}" in rendered
    assert "documentclass" not in rendered


def test_stacks_ignores_fake_syntax_in_comments_and_protects_verbatim() -> None:
    source = r"""% \section{Fake}
\section{Real}
\begin{verbatim}
\begin{theorem}not structure\end{theorem}
\end{verbatim}
\begin{theorem}Actual.\end{theorem}
"""

    rendered = render_external_source_display_markdown("stacks", source)

    assert "Fake" not in rendered
    assert "## Real" in rendered
    assert rendered.count("**Theorem.**") == 1
    assert "*Code example:*" in rendered
    assert r"\begin{theorem}not structure\end{theorem}" in rendered


def test_stacks_keeps_definitions_unknown_commands_malformed_source_and_diagrams_visible() -> (
    None
):
    source = r"""\newcommand{\thing}{A {nested} thing}
Before \unsupported{meaning} after.
\begin{tikzpicture}\draw (0,0);\end{tikzpicture}
Malformed \emph{group
"""

    rendered = render_external_source_display_markdown("stacks", source)

    assert "*TeX definition:*" in rendered
    assert r"\newcommand{\thing}{A {nested} thing}" in rendered
    assert r"`\unsupported{meaning}`" in rendered
    assert "*[Diagram omitted]*" in rendered
    assert r"`\emph`" in rendered
    assert "{group" in rendered


def test_stacks_projects_legacy_group_scoped_font_declarations() -> None:
    source = (
        r"Declare $u^*\theta$ the {\it velvet lift} of $\theta$. "
        r"Before {\it italic and {\bf bold}} after {\rm roman}."
    )

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == (
        r"Declare $u^*\theta$ the *velvet lift* of $\theta$. "
        r"Before *italic and **bold*** after roman."
    )
    assert "```" not in rendered
    assert r"\it" not in rendered
    assert r"\bf" not in rendered


def test_stacks_font_declarations_allow_leading_comments_but_preserve_other_groups() -> (
    None
):
    source = "Before {\n% style note\n\\it emphasized} and {literal {group}}."

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == "Before *emphasized* and {literal {group}}."


def test_stacks_malformed_legacy_declaration_remains_visible_without_swallowing_text() -> (
    None
):
    source = r"Before {\it unfinished after."

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == r"Before {`\it` unfinished after."


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"Grothendieck's \'etale site", "Grothendieck's étale site"),
        (r"Z\"ahler fixtures", "Zähler fixtures"),
        (r"the {\v C}ech complex", "the Čech complex"),
        (r"d\`evissage", "dèvissage"),
        (r"braced \'{e}", "braced é"),
    ],
)
def test_stacks_projects_common_text_accents(source: str, expected: str) -> None:
    assert render_external_source_display_markdown("stacks", source) == expected


def test_stacks_projects_control_spaces_and_footnotes_without_block_fences() -> None:
    source = (
        r"The first phrase.\ The second phrase"
        r"\footnote[2]{Context with $x^2$ and \emph{emphasis}.} continues."
    )

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == (
        "The first phrase. The second phrase "
        "(Context with $x^2$ and *emphasis*.) continues."
    )
    assert "```" not in rendered


def test_stacks_texttt_uses_a_delimiter_longer_than_source_backtick_runs() -> None:
    source = r"\texttt{before ````` after}"

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == "``````before ````` after``````"


@pytest.mark.parametrize("backslash_count", [1, 2, 3, 4])
def test_inline_code_scanner_honors_odd_and_even_backslash_runs(
    backslash_count: int,
) -> None:
    prefix = "\\" * backslash_count
    markdown = prefix + "`one` and ``two``"
    double_opening = markdown.index("``")
    expected = [(double_opening, len(markdown))]
    if backslash_count % 2 == 0:
        expected.insert(0, (backslash_count, backslash_count + len("`one`")))

    assert _markdown_inline_code_spans(markdown) == tuple(expected)


def test_inline_code_scanner_reconsiders_run_after_escaped_backtick() -> None:
    markdown = r"\```code``"

    assert _markdown_inline_code_spans(markdown) == ((2, len(markdown)),)


def test_nlab_keeps_escaped_looking_inline_code_closer_literal() -> None:
    source = r"`<strong>literal</strong>\`"

    rendered = render_external_source_display_markdown("nlab", source)

    assert rendered == source
    assert _markdown_code_spans(rendered) == ((0, len(rendered)),)


def test_markdown_code_scanner_keeps_fences_authoritative_over_backticks() -> None:
    fenced = "```text\nescaped \\` and `plain` and ``paired``\n```\n"
    markdown = fenced + "`outside`"

    assert _markdown_code_spans(markdown) == (
        (0, len(fenced)),
        (len(fenced), len(markdown)),
    )


def test_inline_code_scanner_advances_through_ordered_fences_monotonically() -> None:
    class MonotonicBlockedSpans(tuple[tuple[int, int], ...]):
        last_index = -1
        accessed_indices: list[int]

        def __new__(cls, spans: list[tuple[int, int]]):
            instance = super().__new__(cls, spans)
            instance.accessed_indices = []
            return instance

        def __iter__(self):
            raise AssertionError("ordered blocked spans must not be rescanned")

        def __getitem__(self, index: int):
            assert index >= self.last_index
            self.last_index = index
            self.accessed_indices.append(index)
            return super().__getitem__(index)

    parts: list[str] = []
    fence_spans: list[tuple[int, int]] = []
    expected_inline_spans: list[tuple[int, int]] = []
    offset = 0
    for index in range(250):
        inline = f"`code {index}`\n"
        parts.append(inline)
        expected_inline_spans.append((offset, offset + len(inline) - 1))
        offset += len(inline)
        fence = f"```text\n`inside {index}` \\` escaped\n```\n"
        parts.append(fence)
        fence_spans.append((offset, offset + len(fence)))
        offset += len(fence)
    blocked = MonotonicBlockedSpans(fence_spans)

    assert _markdown_inline_code_spans("".join(parts), blocked=blocked) == tuple(
        expected_inline_spans
    )
    assert blocked.accessed_indices == sorted(blocked.accessed_indices)
    assert set(blocked.accessed_indices) == set(range(len(fence_spans)))


def test_stacks_projects_corpus_block_environments_without_tex_fences() -> None:
    source = r"""\begin{situation}Setup.\end{situation}
\begin{slogan}Remember this.\end{slogan}
\begin{reference}\cite{Source}.\end{reference}
\begin{quote}First line.

Second line.\end{quote}
\begin{center}Centered prose.\end{center}"""
    occurrences = extract_stacks_link_occurrences(source)

    rendered = render_external_source_display_markdown("stacks", source, 0, occurrences)

    assert "**Situation.**\n\nSetup." in rendered
    assert "**Slogan.**\n\nRemember this." in rendered
    assert "**Reference.**\n\n[Source]." in rendered
    assert "> First line.\n>\n> Second line." in rendered
    assert "Centered prose." in rendered
    assert "```" not in rendered


def test_stacks_strips_document_framing_and_supports_starred_headings() -> None:
    source = r"""\begin{document}
\section*{An unnumbered section}
Body.
\end{document}
"""

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == "## An unnumbered section\n\nBody."
    assert "```" not in rendered


def test_stacks_equation_environment_allows_comment_separated_tokens() -> None:
    source = "\\begin % opening\n {align}a &= b\\\\c &= d\\end % closing\n {align}"

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == "$$\n\\begin{aligned}a &= b\\\\c &= d\\end{aligned}\n$$"


@pytest.mark.parametrize(
    ("source", "formula"),
    [
        (r"\begin{equation}x = 1\label{eq:one}\end{equation}", "x = 1"),
        (r"\begin{align}x &= 1\label{eq:one} \\ y &= 2\end{align}", "x &= 1"),
        (r"$$x = 1\label{eq:one}$$", "x = 1"),
    ],
)
def test_stacks_removes_complete_labels_from_math(source: str, formula: str) -> None:
    rendered = render_external_source_display_markdown("stacks", source)

    assert r"\label" not in rendered
    assert formula in rendered
    if "align" in source:
        assert r"y &= 2" in rendered


def test_stacks_preserves_malformed_commented_and_unknown_math_commands() -> None:
    source = (
        "$x + \\mystery{y}$\n"
        "\\begin{equation}z = 2 % \\label{commented}\n"
        "\\label{unclosed\\end{equation}"
    )

    rendered = render_external_source_display_markdown("stacks", source)

    assert r"$x + \mystery{y}$" in rendered
    assert r"% \label{commented}" in rendered
    assert r"\label{unclosed" in rendered


@pytest.mark.parametrize(
    "protected_source",
    [
        r"\newcommand{\foo}{\label{keep}}",
        r"\begin{verbatim}\label{keep}\end{verbatim}",
    ],
)
def test_stacks_keeps_labels_inside_protected_math_source(
    protected_source: str,
) -> None:
    source = f"$a + {protected_source} + b$"

    rendered = render_external_source_display_markdown("stacks", source)

    assert r"\label{keep}" in rendered


@pytest.mark.parametrize(
    ("source", "diagram_source"),
    [
        (r"$\xymatrix{A & B}$", r"\xymatrix{A & B}"),
        (r"$\xymatrix@C=3pc{A & B}$", r"\xymatrix@C=3pc{A & B}"),
        (r"$\xymatrix @C = 3pc{A & B}$", r"\xymatrix @C = 3pc{A & B}"),
        (
            r"\begin{equation}\begin{tikzcd}A & B\end{tikzcd}\end{equation}",
            r"\begin{tikzcd}A & B\end{tikzcd}",
        ),
        (r"\[\includegraphics[width=2cm]{plot.pdf}\]", r"\includegraphics"),
    ],
)
def test_stacks_routes_complete_math_diagrams_to_visible_tex_fallback(
    source: str,
    diagram_source: str,
) -> None:
    rendered = render_external_source_display_markdown("stacks", source)

    assert "*Diagram:*" in rendered
    assert "```tex" in rendered
    assert diagram_source in rendered


def test_stacks_preserves_surrounding_formula_in_math_diagram_fallback() -> None:
    source = r"$x + \tikz{\draw (0,0) -- (1,1);} + y$"

    rendered = render_external_source_display_markdown("stacks", source)

    assert "*Diagram:*" in rendered
    assert source in rendered


def test_stacks_projects_common_prose_line_breaks_without_tex_fallbacks() -> None:
    source = "First\\\\*Second\\\\[6pt]Third\\newline Fourth\\linebreak[4]Fifth"

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == "First  \nSecond  \nThird  \n Fourth  \nFifth"
    assert "```" not in rendered


def test_stacks_optional_titles_use_balanced_display_rendering() -> None:
    source = (
        r"\begin{theorem}[A \textbf{nested {result}} about \(x\) and "
        r"\ref{title-target}]Body.\end{theorem}"
    )
    occurrence = _resolved(
        extract_stacks_link_occurrences(source)[0],
        source="stacks",
        article="topology.tex",
        title="Topology Lemma",
        section_key="tag:ZABC",
    )

    rendered = render_external_source_display_markdown(
        "stacks", source, 0, (occurrence,)
    )

    assert (
        "**Theorem.** (A **nested {result}** about $x$ and "
        "[Topology Lemma](https://stacks.math.columbia.edu/tag/ZABC))" in rendered
    )


def test_stacks_nested_lists_keep_child_and_continuation_ownership() -> None:
    source = r"""\begin{itemize}
\item Parent
\begin{enumerate}
\item Child
\end{enumerate}
Parent continuation.
\item Sibling
\end{itemize}
"""

    rendered = render_external_source_display_markdown("stacks", source)

    assert "- Parent\n\n    1. Child" in rendered
    assert "    Parent continuation." in rendered
    assert "\n- Sibling" in rendered


def test_stacks_alignat_omits_column_count_configuration() -> None:
    source = r"\begin{alignat}{2}a &= b &\quad c &= d\end{alignat}"

    rendered = render_external_source_display_markdown("stacks", source)

    assert "{2}" not in rendered
    assert r"\begin{aligned}a &= b &\quad c &= d\end{aligned}" in rendered


def test_tex_inline_fallback_delimiter_exceeds_every_source_backtick_run() -> None:
    source = "\\unknown{before ````` after}"

    rendered = render_external_source_display_markdown("stacks", source)

    assert rendered == "``````\\unknown{before ````` after}``````"


def test_nlab_preserves_markdown_and_code_but_projects_directives_metadata_links_and_html() -> (
    None
):
    source = r"""# Result
+-- {:.num_theorem #result}
See [[Zeta widget lemma|the result]], [paper](https://example.test/a), and \(x+y\).
<strong>Important</strong><script>alert(1)</script>
=--
category: category theory
!redirect [[Old result]]
```
[[Not a link]]
+-- {:.proof}
=--
```
<svg><path /></svg>
"""
    occurrences = extract_nlab_link_occurrences(source)
    resolved = _resolved(
        occurrences[0],
        source="nlab",
        article="pages/zeta-widget/content.md",
        title="Zeta widget lemma",
    )

    rendered = render_external_source_display_markdown(
        "nlab", source, 0, (resolved, *occurrences[1:])
    )

    assert rendered.startswith("# Result")
    assert "**Theorem.**" in rendered
    assert "[the result](https://ncatlab.org/nlab/show/Zeta+widget+lemma)" in rendered
    assert "[paper](https://example.test/a)" in rendered
    assert "$x+y$" in rendered
    assert "**Important**&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "category theory" not in rendered
    assert "Old result" not in rendered
    assert "[[Not a link]]" in rendered
    assert "+-- {:.proof}" in rendered
    assert "*[Diagram omitted]*" in rendered


def test_nlab_suppresses_reference_images_and_their_definitions() -> None:
    source = """Before ![plot][diagram], ![second][], and ![shortcut].

[diagram]: https://example.test/plot.png
[second]: https://example.test/second.png "title"
[shortcut]: https://example.test/shortcut.png
[ordinary]: https://example.test/page
"""

    rendered = render_external_source_display_markdown("nlab", source)

    assert "*[plot omitted]*" in rendered
    assert "*[second omitted]*" in rendered
    assert "*[shortcut omitted]*" in rendered
    assert "plot.png" not in rendered
    assert "second.png" not in rendered
    assert "shortcut.png" not in rendered
    assert "[ordinary]: https://example.test/page" in rendered


def test_nlab_omits_parser_classified_inline_directives_but_keeps_wiki_links() -> None:
    source = (
        "Before [[!include Hidden Page]] and [[!redirects Old Page]]. "
        "Visible [[Ordinary Page]]."
    )
    occurrences = extract_nlab_link_occurrences(source)

    rendered = render_external_source_display_markdown("nlab", source, 0, occurrences)

    assert "Hidden Page" not in rendered
    assert "Old Page" not in rendered
    assert "Ordinary Page" in rendered


def test_external_markdown_link_preserves_and_encodes_fragment() -> None:
    source = "[paper](https://example.test/a#section/one?mode=full)"
    occurrence = extract_nlab_link_occurrences(source)[0]

    rendered = render_external_source_display_markdown("nlab", source, 0, (occurrence,))

    assert rendered == ("[paper](https://example.test/a#section%2Fone%3Fmode%3Dfull)")


def test_external_fragment_preserves_existing_non_utf8_percent_escape() -> None:
    source = "[paper](https://example.test/a#part%FF)"
    occurrence = extract_nlab_link_occurrences(source)[0]

    rendered = render_external_source_display_markdown("nlab", source, 0, (occurrence,))

    assert rendered == "[paper](https://example.test/a#part%FF)"


def test_nlab_cross_page_and_same_page_links_preserve_native_fragments() -> None:
    source = "[[Target Page#A section|cross]] and [[#Local section|same]]"
    cross, same = extract_nlab_link_occurrences(source)
    resolved = (
        _resolved(
            cross,
            source="nlab",
            article="pages/target/content.md",
            title="Target Page",
            section_key="heading:a-section",
        ),
        _resolved(
            same,
            source="nlab",
            article="pages/current/content.md",
            title="Current Page",
            section_key="heading:local-section",
        ),
    )

    rendered = render_external_source_display_markdown("nlab", source, 0, resolved)

    assert "[cross](https://ncatlab.org/nlab/show/Target+Page#A+section)" in rendered
    assert (
        "[same](https://ncatlab.org/nlab/show/Current+Page#Local+section)" in rendered
    )


def test_nlab_fragment_preserves_percent_encoded_literal_plus() -> None:
    source = "[[Target Page#C%2B%2B|section]]"
    occurrence = _resolved(
        extract_nlab_link_occurrences(source)[0],
        source="nlab",
        article="pages/target/content.md",
        title="Target Page",
        section_key="heading:c-plus-plus",
    )

    rendered = render_external_source_display_markdown("nlab", source, 0, (occurrence,))

    assert rendered == ("[section](https://ncatlab.org/nlab/show/Target+Page#C%2B%2B)")


def test_resolved_markdown_and_html_anchors_preserve_fragments() -> None:
    source = (
        "[section](https://ncatlab.org/nlab/show/Target#A+section) and "
        '<a href="https://en.wikipedia.org/wiki/Zeta_widget_(fixture)#Definition">'
        "definition</a>"
    )
    nlab, wikipedia = extract_nlab_link_occurrences(source)
    occurrences = (
        _resolved(
            nlab,
            source="nlab",
            article="pages/target/content.md",
            title="Target",
            section_key="heading:a-section",
        ),
        _resolved(
            wikipedia,
            source="wikipedia",
            article="Zeta_widget_(fixture)",
            title="Zeta widget (fixture)",
            section_key="heading:definition",
        ),
    )

    rendered = render_external_source_display_markdown("nlab", source, 0, occurrences)

    assert "[section](https://ncatlab.org/nlab/show/Target#A+section)" in rendered
    assert (
        "[definition](https://en.wikipedia.org/wiki/Zeta_widget_%28fixture%29#Definition)"
        in rendered
    )


def test_resolved_stacks_href_preserves_fragment() -> None:
    source = r"\href{https://stacks.math.columbia.edu/tag/Z0AA#Lemma}{the lemma}"
    occurrence = _resolved(
        extract_stacks_link_occurrences(source)[0],
        source="stacks",
        article="fixture-algebra.tex",
        title="Algebra Lemma",
        section_key="tag:Z0AA",
    )

    rendered = render_external_source_display_markdown(
        "stacks", source, 0, (occurrence,)
    )

    assert rendered == ("[the lemma](https://stacks.math.columbia.edu/tag/Z0AA#Lemma)")


def test_nlab_fence_protection_requires_a_long_enough_closer() -> None:
    source = """````markdown
![inside][remote]
```
still fenced [[Target]]
````
[remote]: https://example.test/image.png
"""
    occurrences = extract_nlab_link_occurrences(source)

    rendered = render_external_source_display_markdown("nlab", source, 0, occurrences)

    assert "![inside][remote]" in rendered
    assert "still fenced [[Target]]" in rendered
    assert "[remote]: https://example.test/image.png" in rendered


def test_protected_fence_and_verbatim_contents_are_not_normalized() -> None:
    nlab = "```text\r\nline with spaces   \r\n\r\n\r\n```\r\n"
    stacks = "\\begin{verbatim}\r\nline with spaces   \r\n\r\n\r\n\\end{verbatim}\r\n"

    assert nlab.rstrip("\r\n") == render_external_source_display_markdown("nlab", nlab)
    rendered_stacks = render_external_source_display_markdown("stacks", stacks)
    assert stacks.rstrip("\r\n") in rendered_stacks


def test_occurrence_offsets_are_absolute_and_partial_occurrences_are_ignored() -> None:
    parent = "prefix [[Target|label]] suffix"
    occurrence = _resolved(
        extract_nlab_link_occurrences(parent)[0],
        source="nlab",
        article="target.md",
        title="Target",
    )
    start = parent.index("[[")
    fragment = parent[start : occurrence.end_offset]

    assert (
        render_external_source_display_markdown("nlab", fragment, start, (occurrence,))
        == "[label](https://ncatlab.org/nlab/show/Target)"
    )
    assert (
        render_external_source_display_markdown(
            "nlab", fragment[:-1], start, (occurrence,)
        )
        == fragment[:-1]
    )


def test_renderer_is_deterministic_versioned_and_rejects_invalid_inputs() -> None:
    assert EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION.endswith("-v1")
    assert render_external_source_display_markdown("nlab", "text") == "text"
    assert render_external_source_display_markdown("nlab", "text") == "text"
    with pytest.raises(ValueError, match="unsupported external source"):
        render_external_source_display_markdown("unknown", "text")
    with pytest.raises(ValueError, match="non-negative"):
        render_external_source_display_markdown("nlab", "text", -1)


def test_wikipedia_display_preserves_markdown_labels_and_exact_tex() -> None:
    source = "A **widget** has [a fixture key](./Fixture_key) $e$ with $ex=x$."
    assert render_external_source_display_markdown("wikipedia", source) == source


def test_fetch_line_window_span_preserves_crlf_and_truncated_prefixes() -> None:
    markdown = "first\r\nsecond\r\nthird"

    assert _line_window_character_span(
        markdown,
        start_line=1,
        end_line=2,
        truncated_by="line_limit",
        canonical_text="first\nsecond",
    ) == (0, 13)
    assert _line_window_character_span(
        markdown,
        start_line=2,
        end_line=2,
        truncated_by="total_chars",
        canonical_text="sec",
    ) == (7, 10)


def test_markdown_fence_scanner_uses_line_state_for_renderer_labels() -> None:
    class PrefixSliceRejectingString(str):
        def __getitem__(self, key: int | slice) -> str:
            if isinstance(key, slice) and key.start is None:
                raise AssertionError("fence labels must not rescan a text prefix")
            return super().__getitem__(key)

    labels = ("*Code example:*", "*Diagram:*", "*TeX definition:*")
    parts: list[str] = []
    expected: list[tuple[int, int]] = []
    offset = 0
    for index in range(250):
        line_ending = "\r\n" if index % 2 else "\n"
        label = labels[index % len(labels)]
        if index % 4 == 3:
            prefix = f"{label}{line_ending}ordinary line{line_ending}"
            owned_label_length = 0
        else:
            blank_line = line_ending if index % 5 == 0 else ""
            prefix = f"  {label}  {line_ending}{blank_line}"
            owned_label_length = len(prefix)
        fence = f"```tex{line_ending}body {index}{line_ending}```{line_ending}"
        parts.extend((prefix, fence))
        fence_start = offset + len(prefix)
        expected.append(
            (
                fence_start - owned_label_length,
                fence_start + len(fence),
            )
        )
        offset += len(prefix) + len(fence)

    markdown = PrefixSliceRejectingString("".join(parts))

    assert _markdown_fence_spans(markdown) == tuple(expected)


def test_markdown_math_scanner_advances_through_ordered_code_spans() -> None:
    class CountingBlockedSpans(tuple[tuple[int, int], ...]):
        accessed_indices: list[int]

        def __new__(cls, spans: list[tuple[int, int]]):
            instance = super().__new__(cls, spans)
            instance.accessed_indices = []
            return instance

        def __iter__(self):
            raise AssertionError("ordered blocked spans must not be rescanned")

        def __getitem__(self, index: int):
            self.accessed_indices.append(index)
            return super().__getitem__(index)

    parts = ["$before "]
    blocked_spans: list[tuple[int, int]] = []
    offset = len(parts[0])
    for index in range(250):
        code = f"`protected ${index}$`"
        parts.append(code)
        blocked_spans.append((offset, offset + len(code)))
        offset += len(code)
        separator = f" ordinary \\$ {index} "
        parts.append(separator)
        offset += len(separator)
    parts.append("after$")
    markdown = "".join(parts)
    blocked = CountingBlockedSpans(blocked_spans)

    assert _markdown_math_spans(markdown, blocked=blocked) == ((0, len(markdown)),)
    assert len(blocked.accessed_indices) < 12 * len(blocked_spans)
    assert set(blocked.accessed_indices) == set(range(len(blocked_spans)))


def test_markdown_protected_scanner_keeps_code_dollars_inert() -> None:
    inline = "`inline $5 and $$display$$`"
    fence = "```tex\n$fenced$ and $$also fenced$$\n```\n"
    markdown = f"{inline}\n{fence}$real$ and $$display$$"
    inline_end = len(inline)
    fence_start = inline_end + 1
    fence_end = fence_start + len(fence)
    real_start = fence_end
    display_start = markdown.index("$$display$$", real_start)

    assert _markdown_protected_spans(markdown) == (
        (0, inline_end),
        (fence_start, fence_end),
        (real_start, real_start + len("$real$")),
        (display_start, display_start + len("$$display$$")),
    )


def test_search_display_bound_does_not_slice_through_math() -> None:
    prose = "ordinary 100% prose "
    prefix = prose + "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(prose) - 3)
    display = f"{prefix}$abcdef$ trailing"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == prefix
    assert len(bounded) <= EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS


@pytest.mark.parametrize("delimiter", ["$", "$$"])
def test_search_display_bound_retreats_before_complete_math(delimiter: str) -> None:
    prefix = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - 2)
    display = f"{prefix}{delimiter}abcdef{delimiter} trailing"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == prefix


def test_search_display_bound_marks_oversized_leading_math() -> None:
    display = f"${'x' * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS}$ trailing"

    bounded = _bounded_search_display_markdown(display)

    assert "Preview omitted" in bounded
    assert len(bounded) <= EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS


@pytest.mark.parametrize(
    "source",
    [
        "\\unknown{" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "}",
        "\\unknown{before ````` "
        + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS)
        + " after}",
    ],
)
def test_search_display_bound_does_not_slice_renderer_tex_fallback(source: str) -> None:
    display = render_external_source_display_markdown("stacks", source)
    assert len(display) > EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS

    bounded = _bounded_search_display_markdown(display)

    assert "Preview omitted" in bounded
    assert "`" not in bounded


def test_search_display_bound_does_not_slice_ordinary_inline_code() -> None:
    prefix = "Visible preview. "
    code = "`" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "`"

    bounded = _bounded_search_display_markdown(prefix + code)

    assert bounded == prefix.rstrip()


def test_search_display_bound_ignores_escaped_literal_before_inline_code() -> None:
    prefix = r"Visible escaped \` literal. "
    code = "`" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "`"

    bounded = _bounded_search_display_markdown(prefix + code)

    assert bounded == prefix.rstrip()


def test_search_display_bound_accepts_escaped_looking_inline_closer() -> None:
    prefix = "Visible preview. "
    code = "`" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + r"\`"

    bounded = _bounded_search_display_markdown(prefix + code)

    assert bounded == prefix.rstrip()


def test_search_display_bound_protects_tex_fallback_after_escaped_backtick() -> None:
    prefix = r"Visible escaped \` literal. "
    source = r"\unknown{" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "}"
    fallback = render_external_source_display_markdown("stacks", source)
    assert fallback.startswith("`")

    bounded = _bounded_search_display_markdown(prefix + fallback)

    assert bounded == prefix.rstrip()


def test_search_display_bound_keeps_code_dollars_inert_for_following_math() -> None:
    code = "`price is $5` "
    prose = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(code) - 10)
    display = code + prose + "$formula crossing the bound$"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == (code + prose).rstrip()


def test_search_display_bound_keeps_dollars_in_code_inert_after_escaped_tick() -> None:
    prefix = r"Escaped \` literal and `price is $5` "
    prose = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(prefix) - 10)
    display = prefix + prose + "$formula crossing the bound$"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == (prefix + prose).rstrip()


@pytest.mark.parametrize(
    ("prefix", "protected"),
    [
        ("$math$ ", "`code`"),
        ("`code` ", "$math$"),
    ],
)
def test_search_display_bound_preserves_adjacent_code_and_math(
    prefix: str, protected: str
) -> None:
    filler = "x" * (
        EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(prefix) - len(protected) + 1
    )

    bounded = _bounded_search_display_markdown(prefix + filler + protected)

    assert bounded == (prefix + filler).rstrip()


def test_search_display_bound_keeps_inline_code_ending_at_bound() -> None:
    code = "`complete`"
    prefix = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(code))

    bounded = _bounded_search_display_markdown(prefix + code + " trailing")

    assert bounded == prefix + code


def test_fetch_display_bound_does_not_slice_inline_code() -> None:
    fetch_bound = EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS
    prefix = r"Visible fetch preview with escaped \` literal. "
    code = "`` " + ("x" * fetch_bound) + "` ``"

    bounded = _bounded_display_markdown(prefix + code, max_code_points=fetch_bound)

    assert bounded == prefix.rstrip()


def test_search_display_bound_replaces_labeled_leading_fallback() -> None:
    source = (
        "\\begin{verbatim}"
        + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS)
        + "\\end{verbatim}"
    )
    display = render_external_source_display_markdown("stacks", source)
    assert display.startswith("*Code example:*\n```tex")

    bounded = _bounded_search_display_markdown(display)

    assert "Preview omitted" in bounded
    assert "Code example" not in bounded


def test_search_display_bound_retreats_before_long_tilde_fence() -> None:
    prefix = "Visible preview.\n\n"
    fence = "~~~~~tex\n" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "\n~~~~~"

    bounded = _bounded_search_display_markdown(prefix + fence)

    assert bounded == prefix.rstrip()


def test_fetch_preview_limit_matches_line_window_public_contract() -> None:
    assert EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS == (
        EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
    )


async def test_fetch_display_projection_composes_persisted_chunk_rows() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="page.md",
        title="Page",
        canonical_url="https://ncatlab.org/nlab/show/Page",
        markdown="exact",
        sections=[],
    )
    session = AsyncMock(spec=AsyncSession)
    session.execute.return_value = SimpleNamespace(
        all=lambda: [("first", "FIRST"), ("second", "SECOND")]
    )

    display = await _render_fetch_display_markdown(
        session,
        document=document,
        source=ExternalSource.NLAB,
        start_offset=1,
        canonical_text="xac",
    )

    assert display == "FIRST\n\nSECOND"


async def test_fetch_display_projection_rejects_blank_persisted_chunk() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="page.md",
        title="Page",
        canonical_url="https://ncatlab.org/nlab/show/Page",
        markdown="exact",
        sections=[],
    )
    session = AsyncMock(spec=AsyncSession)
    session.execute.return_value = SimpleNamespace(all=lambda: [("corrupt", "  ")])

    with pytest.raises(ExternalSourceInvariantError, match="blank display Markdown"):
        await _render_fetch_display_markdown(
            session,
            document=document,
            source=ExternalSource.NLAB,
            start_offset=0,
            canonical_text="exact",
        )
