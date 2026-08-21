from __future__ import annotations

from doc_processing.tex_source.latex_utils.syntax.environments import (
    scan_latex_document,
    scan_latex_environment_spans,
    unmatched_latex_environment_starts,
)
from doc_processing.tex_source.latex_utils.syntax.labels import (
    leading_latex_label,
    scan_latex_labels,
)


def test_environment_scanner_handles_comments_optional_args_stars_and_nesting() -> None:
    source = r"""% \begin{lemma}ignored\end{lemma}
\begin{lemma*}
% title follows a comment
[Nested [title]]
\label{lemma-real}
\begin{equation}x=y\end{equation}
\end{lemma*}
"""

    scan = scan_latex_document(source, ("lemma", "equation"))

    assert [environment.name for environment in scan.environments] == [
        "lemma*",
        "equation",
    ]
    lemma = scan.environments[0]
    assert lemma.optional_args == ("Nested [title]",)
    assert leading_latex_label(source, lemma.body_start) == "lemma-real"
    assert lemma.source(source).startswith("\\begin{lemma*}")
    assert lemma.source(source).endswith("\\end{lemma*}")


def test_generic_environment_scan_reports_only_real_unmatched_begins() -> None:
    source = r"""\newcommand{\fake}{\begin{inside_definition}}
% \begin{inside_comment}
\begin{verbatim}\begin{inside_verbatim}\end{verbatim}
$\begin{inside_math}$
\\begin{escaped}
\begin{balanced}\end{balanced}
\begin{unmatched}
"""

    spans = scan_latex_environment_spans(source)
    unmatched = unmatched_latex_environment_starts(source)

    assert [(span.name, span.source(source)) for span in spans] == [
        ("balanced", r"\begin{balanced}\end{balanced}")
    ]
    assert unmatched == (source.index(r"\begin{unmatched}"),)


def test_label_scanner_ignores_commented_and_escaped_commands() -> None:
    source = "% \\label{commented}\n\\\\label{escaped}\n\\label{real}\n"

    assert [
        (label.value, source[label.start : label.end])
        for label in scan_latex_labels(source)
    ] == [("real", r"\label{real}")]
