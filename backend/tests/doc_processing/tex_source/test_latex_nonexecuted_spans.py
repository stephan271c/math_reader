from __future__ import annotations

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.tex_source.latex_utils.references.mentions import (
    extract_reference_mentions_from_text,
)
from doc_processing.tex_source.latex_utils.syntax.definitions import (
    collect_latex_definitions,
)
from doc_processing.tex_source.latex_utils.syntax.math_spans import (
    collect_latex_nonexecuted_spans,
    collect_latex_protected_spans,
)


def _command_mentions(text: str) -> list[tuple[str, str, int]]:
    mentions = extract_reference_mentions_from_text(
        text,
        reference_policy=ReferencePolicy(),
        ignored_spans=collect_latex_nonexecuted_spans(text),
    )
    return [
        (mention.command, mention.label, mention.char_start)
        for mention in mentions
        if mention.command is not None and mention.char_start is not None
    ]


@pytest.mark.parametrize(
    "definition_command",
    ["newcommand", "renewcommand", "providecommand", "DeclareRobustCommand"],
)
def test_comment_separated_command_definition_body_is_nonexecuted(
    definition_command: str,
) -> None:
    text = (
        f"\\{definition_command}{{\\hidden}}% definition note\n"
        "{\\ref{ghost}}\n"
        "\\ref{live}"
    )

    [definition] = collect_latex_definitions(text)

    assert definition.body == r"\ref{ghost}"
    assert definition.end == text.index("\n", text.index(r"\ref{ghost}"))
    assert _command_mentions(text) == [("ref", "live", text.index(r"\ref{live}"))]


def test_comment_separated_optional_count_and_default_keep_body_nonexecuted() -> None:
    text = (
        r"\newcommand{\hidden}% name note"
        "\n"
        r"[2]% count note"
        "\n"
        r"[default]% default note"
        "\n"
        r"{\ref{#1}\ref{#2}}"
        "\n"
        r"\ref{live}"
    )

    [definition] = collect_latex_definitions(text)

    assert definition.arg_count == 2
    assert definition.body == r"\ref{#1}\ref{#2}"
    assert _command_mentions(text) == [("ref", "live", text.index(r"\ref{live}"))]


def test_environment_definition_uses_comment_aware_argument_boundaries() -> None:
    text = (
        r"\newenvironment% command note"
        "\n"
        r"{hidden}% name note"
        "\n"
        r"[1]% count note"
        "\n"
        r"[default]% default note"
        "\n"
        r"{\ref{begin-hidden}}% begin note"
        "\n"
        r"{\ref{end-hidden}}"
        "\n"
        r"\ref{live}"
    )

    [definition] = collect_latex_definitions(text)

    assert definition.body == "\\ref{begin-hidden}\n\\ref{end-hidden}"
    assert _command_mentions(text) == [("ref", "live", text.index(r"\ref{live}"))]


def test_unterminated_protected_environment_is_nonexecuted_through_eof() -> None:
    text = (
        r"\ref{before}"
        r"\begin{theorem}\begin{verbatim}\ref{ghost}\end{theorem}"
    )
    protected_start = text.index(r"\begin{verbatim}")

    assert collect_latex_protected_spans(text) == [(protected_start, len(text))]
    assert _command_mentions(text) == [("ref", "before", 0)]


def test_protected_begin_inside_definition_does_not_mask_later_live_source() -> None:
    text = r"\newcommand{\hidden}{\begin{verbatim}}\ref{live}"
    live_start = text.index(r"\ref{live}")

    assert collect_latex_nonexecuted_spans(text) == [(0, live_start)]
    assert _command_mentions(text) == [("ref", "live", live_start)]


def test_closed_and_commented_protected_regions_preserve_live_offsets() -> None:
    text = (
        r"\ref{before}"
        r"\begin{verbatim}\ref{ghost}\end{verbatim}"
        r"\ref{after}"
        "\n% "
        r"\begin{verbatim}\ref{commented-ghost}"
        "\n"
        r"\ref{after-comment}"
    )

    assert _command_mentions(text) == [
        ("ref", "before", text.index(r"\ref{before}")),
        ("ref", "after", text.index(r"\ref{after}")),
        ("ref", "after-comment", text.index(r"\ref{after-comment}")),
    ]
