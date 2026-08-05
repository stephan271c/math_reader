from __future__ import annotations

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.tex_source.latex_utils.references.mentions import (
    extract_reference_mentions_from_text,
)
from doc_processing.tex_source.latex_utils.syntax.math_spans import (
    collect_latex_nonexecuted_spans,
)
from doc_processing.research_pipeline.s05_postprocess.reference_mentions import (
    extract_references_from_text,
)


def _citation_locator_payloads(
    *,
    raw: str,
    citation: str,
    citation_items: tuple[str, ...],
) -> list[dict[str, object]]:
    return [
        {
            "raw": raw,
            "kind": "semantic",
            "citation": citation,
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": citation_item,
        }
        for citation_item in citation_items
    ]


@pytest.mark.parametrize(
    ("text", "expected_refs"),
    [
        (
            "By Theorem 2.1 [AB16].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [AB16]",
                citation="[AB16]",
                citation_items=("AB16",),
            ),
        ),
        (
            "By Theorem 2.1 [Smith].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [Smith]",
                citation="[Smith]",
                citation_items=("Smith",),
            ),
        ),
        (
            "By Theorem 2.1 [AB16, CD17].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [AB16, CD17]",
                citation="[AB16, CD17]",
                citation_items=("AB16", "CD17"),
            ),
        ),
        (
            "By Theorem 2.1 [Smith, Jones].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [Smith, Jones]",
                citation="[Smith, Jones]",
                citation_items=("Smith", "Jones"),
            ),
        ),
        (
            "By [AB16, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[AB16, Theorem 2.1]",
                citation="[AB16, Theorem 2.1]",
                citation_items=("AB16",),
            ),
        ),
        (
            "By [AB16, CD17, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[AB16, CD17, Theorem 2.1]",
                citation="[AB16, CD17, Theorem 2.1]",
                citation_items=("AB16", "CD17"),
            ),
        ),
        (
            "By [Smith, Jones, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[Smith, Jones, Theorem 2.1]",
                citation="[Smith, Jones, Theorem 2.1]",
                citation_items=("Smith", "Jones"),
            ),
        ),
        (
            "By [Smith, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[Smith, Theorem 2.1]",
                citation="[Smith, Theorem 2.1]",
                citation_items=("Smith",),
            ),
        ),
    ],
    ids=[
        "prefix-single",
        "prefix-alpha-single",
        "prefix-multi",
        "prefix-alpha-multi",
        "grouped-single",
        "grouped-multi",
        "grouped-alpha-multi",
        "grouped-alpha-single",
    ],
)
def test_extract_reference_mentions_preserves_citation_locator_payloads(
    text: str,
    expected_refs: list[dict[str, object]],
) -> None:
    refs = extract_references_from_text(
        text,
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == expected_refs


@pytest.mark.parametrize(
    "citation_group",
    [
        "[AB16, CD17, Theorem 2.1]",
        "[Smith, Jones, Theorem 2.1]",
    ],
)
def test_semantic_group_items_are_independent_mentions_with_one_raw_span(
    citation_group: str,
) -> None:
    text = f"By {citation_group}."

    mentions = extract_reference_mentions_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )

    assert [mention.citation_items for mention in mentions] == [
        (citation_group.split(",")[0].removeprefix("["),),
        (citation_group.split(",")[1].strip(),),
    ]
    assert [mention.raw_text for mention in mentions] == [citation_group] * 2
    assert len({(mention.char_start, mention.char_end) for mention in mentions}) == 1


def test_extract_reference_mentions_rejects_prose_polluted_citation_locator() -> None:
    refs = extract_references_from_text(
        "By [HK19, computation, Corollary 5.7] we conclude.",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == []


def test_extract_reference_mentions_guarded_textual_ignores_cite_commands() -> None:
    mentions = extract_reference_mentions_from_text(
        r"\cite{thm.2.1} and Theorem 2.1",
        reference_policy=ReferencePolicy(),
    )

    textual_mentions = [
        mention for mention in mentions if mention.metadata.get("_textual_absolute")
    ]
    assert [(mention.ref_type, mention.locator) for mention in textual_mentions] == [
        ("theorem", "2.1")
    ]


def test_extract_reference_mentions_guarded_textual_ignores_label_commands() -> None:
    mentions = extract_reference_mentions_from_text(
        r"\label{rem:3-parameter-labelings} and Remark 4",
        reference_policy=ReferencePolicy(),
    )

    textual_mentions = [
        mention for mention in mentions if mention.metadata.get("_textual_absolute")
    ]
    assert [(mention.ref_type, mention.locator) for mention in textual_mentions] == [
        ("remark", "4")
    ]


def test_extract_reference_mentions_guarded_textual_rejects_truncated_tokens() -> None:
    mentions = extract_reference_mentions_from_text(
        "See defn:3-parameter-labelings and Definition 2",
        reference_policy=ReferencePolicy(),
    )

    textual_mentions = [
        mention for mention in mentions if mention.metadata.get("_textual_absolute")
    ]
    assert [(mention.ref_type, mention.locator) for mention in textual_mentions] == [
        ("definition", "2")
    ]


def test_extract_reference_mentions_keeps_legacy_extractor_payloads() -> None:
    text = r"By \ref{thm:one}, Theorems 2.1 and 2.2, (3.4), and \cite{Smith24}."
    policy = ReferencePolicy(profile="gold")

    mentions = extract_reference_mentions_from_text(text, reference_policy=policy)
    payloads = extract_references_from_text(text, reference_policy=policy)

    assert [mention.raw_text for mention in mentions] == [
        payload["raw"] for payload in payloads
    ]
    assert any(payload.get("_textual_grouped") for payload in payloads)
    assert any(payload.get("_equation_labels") == ["3.4"] for payload in payloads)


def test_common_label_commands_retain_exact_spans_and_range_endpoints() -> None:
    text = (
        r"See \crefrange{first}{last}, \Crefrange{Upper.A}{Upper.B}, "
        r"\cpageref{page:key}, and \nameref{name:key}."
    )

    mentions = extract_reference_mentions_from_text(
        text, reference_policy=ReferencePolicy()
    )
    command_mentions = [mention for mention in mentions if mention.command]

    assert [(mention.command, mention.label) for mention in command_mentions] == [
        ("crefrange", "first"),
        ("crefrange", "last"),
        ("crefrange", "Upper.A"),
        ("crefrange", "Upper.B"),
        ("cpageref", "page:key"),
        ("nameref", "name:key"),
    ]
    assert all(
        mention.char_start is not None
        and mention.char_end is not None
        and text[mention.char_start : mention.char_end] == mention.raw_text
        for mention in command_mentions
    )


def test_commented_and_doubled_slash_commands_emit_no_mentions() -> None:
    text = "% \\nameref{commented}\n" r"\\ref{escaped} \ref{live}"

    mentions = extract_reference_mentions_from_text(
        text, reference_policy=ReferencePolicy()
    )
    command_mentions = [mention for mention in mentions if mention.command]

    assert [(mention.command, mention.label) for mention in command_mentions] == [
        ("ref", "live")
    ]
    assert (
        text[command_mentions[0].char_start : command_mentions[0].char_end]
        == r"\ref{live}"
    )


def test_nonexecuted_reference_commands_emit_no_mentions_but_adjacent_live_ones_do() -> (
    None
):
    text = (
        r"\ref{before-verbatim}"
        r"\begin{verbatim}\ref{verbatim}\nameref{verbatim-name}"
        r"\crefrange{verbatim-first}{verbatim-last}\end{verbatim}"
        r"\nameref{after-verbatim}"
        r"\begin{comment}\ref{commented}\nameref{commented-name}"
        r"\crefrange{comment-first}{comment-last}\end{comment}"
        r"\newcommand{\hiddenrefs}{\ref{defined}\nameref{defined-name}"
        r"\crefrange{defined-first}{defined-last}}"
        "\n"
        r"\crefrange{live-first}% source note"
        "\n  {live-last}"
    )

    mentions = extract_reference_mentions_from_text(
        text,
        reference_policy=ReferencePolicy(),
        ignored_spans=(ignored := collect_latex_nonexecuted_spans(text)),
    )
    command_mentions = [mention for mention in mentions if mention.command]

    assert [(mention.command, mention.label) for mention in command_mentions] == [
        ("ref", "before-verbatim"),
        ("nameref", "after-verbatim"),
        ("crefrange", "live-first"),
        ("crefrange", "live-last"),
    ]
    assert all(
        mention.char_start is not None
        and mention.char_end is not None
        and text[mention.char_start : mention.char_end] == mention.raw_text
        for mention in command_mentions
    )
    assert command_mentions[-1].raw_text == (
        "\\crefrange{live-first}% source note\n  {live-last}"
    )
    assert all(
        mention.char_start is None
        or mention.char_end is None
        or (
            not any(
                ignored_start <= mention.char_start < ignored_end
                for ignored_start, ignored_end in ignored
            )
            if mention.command is not None
            else not any(
                mention.char_start < ignored_end and ignored_start < mention.char_end
                for ignored_start, ignored_end in ignored
            )
        )
        for mention in mentions
    )


def test_nonexecuted_spans_filter_every_reference_mention_kind() -> None:
    text = (
        r"\cite{live-source} Theorem 8 and (10). "
        r"\begin{verbatim}\cite{hidden-source} Theorem 7 and (9) "
        r"[Hidden2024]\end{verbatim}"
    )
    ignored = collect_latex_nonexecuted_spans(text)

    mentions = extract_reference_mentions_from_text(
        text,
        reference_policy=ReferencePolicy(
            enable_bracket_citations=True,
            textual_absolute_mode="legacy",
        ),
        ignored_spans=ignored,
    )

    assert mentions
    assert any("live-source" in mention.raw_text for mention in mentions)
    assert all(
        mention.char_start is None
        or mention.char_end is None
        or not any(
            mention.char_start < ignored_end and ignored_start < mention.char_end
            for ignored_start, ignored_end in ignored
        )
        for mention in mentions
    )


def test_hidden_semantic_locator_cannot_suppress_identical_live_textual_reference() -> (
    None
):
    text = (
        r"\begin{verbatim}Theorem 2.1 [AB16]\end{verbatim} "
        "Theorem 2.1"
    )
    ignored = collect_latex_nonexecuted_spans(text)

    mentions = extract_reference_mentions_from_text(
        text,
        reference_policy=ReferencePolicy(textual_absolute_mode="legacy"),
        ignored_spans=ignored,
    )

    live_start = text.rindex("Theorem 2.1")
    assert any(
        mention.ref_type == "theorem"
        and mention.locator == "2.1"
        and mention.char_start == live_start
        for mention in mentions
    )
    assert all(
        mention.char_start is None
        or not any(start <= mention.char_start < end for start, end in ignored)
        for mention in mentions
    )


def test_malformed_range_is_bounded_and_keeps_two_abstaining_endpoints() -> None:
    text = r"See \crefrange{first}{unterminated"

    mentions = extract_reference_mentions_from_text(
        text, reference_policy=ReferencePolicy()
    )
    command_mentions = [mention for mention in mentions if mention.command]

    assert len(command_mentions) == 2
    assert all(
        mention.metadata.get("reference_command_reason") == "unclosed_argument"
        for mention in command_mentions
    )
    assert all(
        mention.metadata.get("unsupported_dynamic_label") is True
        for mention in command_mentions
    )


def test_dynamic_labels_and_unsupported_wrappers_are_bounded_abstentions() -> None:
    text = r"See \ref{\dynamiclabel} and \hyperref[target]{dynamic text}."

    mentions = extract_reference_mentions_from_text(
        text, reference_policy=ReferencePolicy()
    )

    assert [mention.metadata for mention in mentions if mention.command] == [
        {"target": None, "unsupported_dynamic_label": True},
        {"unsupported_reference_wrapper": True},
    ]


def test_nested_dynamic_commands_keep_full_spans_and_are_masked_from_prose() -> None:
    text = (
        r"See \ref{\lookup{thm:one}}, \crefrange{first}{\last{key}}, "
        r"and \hyperref[target]{Theorem {2}}."
    )

    mentions = extract_reference_mentions_from_text(
        text, reference_policy=ReferencePolicy()
    )
    command_mentions = [mention for mention in mentions if mention.command]

    assert [mention.raw_text for mention in command_mentions] == [
        r"\ref{\lookup{thm:one}}",
        r"\crefrange{first}{\last{key}}",
        r"\crefrange{first}{\last{key}}",
        r"\hyperref[target]{Theorem {2}}",
    ]
    assert [
        mention.metadata.get("unsupported_dynamic_label")
        for mention in command_mentions
    ] == [True, None, True, None]
    assert command_mentions[-1].metadata == {"unsupported_reference_wrapper": True}
    assert all(
        text[mention.char_start : mention.char_end] == mention.raw_text
        for mention in command_mentions
        if mention.char_start is not None and mention.char_end is not None
    )
    assert not any(mention.metadata.get("_textual_absolute") for mention in mentions)


def test_custom_typed_prose_preserves_source_discriminator() -> None:
    mentions = extract_reference_mentions_from_text(
        "Widget 2 and Gadget 2",
        reference_policy=ReferencePolicy(),
        source_type_names={"Widget": "widget", "Gadget": "gadget"},
    )

    assert [(mention.ref_type, mention.locator) for mention in mentions] == [
        ("widget", "2"),
        ("gadget", "2"),
    ]
    assert all(
        mention.metadata.get("_source_type_discriminator") is True
        for mention in mentions
    )
