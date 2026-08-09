from __future__ import annotations

from dataclasses import replace

from doc_processing.layout.artifacts.bbox_index import OcrPageMarkdownSpan
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.contracts import ReconciliationPolicy
from doc_processing.reconciliation.location import build_ocr_location_index
from doc_processing.reconciliation.page_search import locate_with_page_hints
from doc_processing.reconciliation.source_order import (
    SourceOrderAnchor,
    SourceOrderSearchBound,
    plan_source_order_search_bound,
)
from doc_processing.tex_source.contracts import TexDocumentPosition
from doc_processing.text_spans import TextSpan
from tests.doc_processing.reconciliation.scenarios import (
    tex_proof,
    tex_result,
    tex_statement,
)


def _paged_markdown(*pages: str) -> tuple[str, tuple[OcrPageMarkdownSpan, ...]]:
    markdown_parts: list[str] = []
    spans: list[OcrPageMarkdownSpan] = []
    cursor = 0
    for page_index, page in enumerate(pages):
        if markdown_parts:
            markdown_parts.append("\n\n")
            cursor += 2
        start = cursor
        markdown_parts.append(page)
        cursor += len(page)
        spans.append(OcrPageMarkdownSpan(page_index, start, cursor))
    return "".join(markdown_parts), tuple(spans)


def test_page_neighbor_bootstraps_an_otherwise_ambiguous_statement() -> None:
    statement_text = "Repeated theorem content is exact and sufficiently distinctive."
    markdown, page_spans = _paged_markdown(
        statement_text,
        "First filler page has unrelated prose.",
        "Second filler page has unrelated prose.",
        "Third filler page has unrelated prose.",
        statement_text,
    )
    statement = replace(
        tex_statement(0, statement_text),
        compiled_page_indices=(3,),
    )

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        page_markdown_spans=page_spans,
        collect_matcher_diagnostics=True,
    )

    location = dict(result.statement_locations)[0]
    assert location.span.start == markdown.rindex(statement_text)
    assert result.page_hint_search_counts.page_window_matches == 1


def test_page_search_widens_to_two_pages_before_global_fallback() -> None:
    statement_text = "Widened page theorem content remains an exact repeated fragment."
    markdown, page_spans = _paged_markdown(
        "Hint page has unrelated prose.",
        "Adjacent page also has unrelated prose.",
        statement_text,
        "Another unrelated page separates the copies.",
        statement_text,
    )
    statement = replace(
        tex_statement(0, statement_text),
        compiled_page_indices=(0,),
    )

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        page_markdown_spans=page_spans,
        collect_matcher_diagnostics=True,
    )

    location = dict(result.statement_locations)[0]
    assert location.span.start == markdown.index(statement_text)
    assert result.page_hint_search_counts.widened_window_matches == 1


def test_page_window_intersects_the_monotonic_anchor_bound() -> None:
    statement_text = "Intersected search bounds disambiguate this repeated theorem."
    markdown, page_spans = _paged_markdown(
        "Opening material is unrelated.",
        statement_text,
        "The monotonic anchor separates the repeated fragments.",
        statement_text,
    )
    anchor_text = "The monotonic anchor separates the repeated fragments."
    anchor_start = markdown.index(anchor_text)
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="target",
        document_position=TexDocumentPosition(2, 0),
        anchors=(
            SourceOrderAnchor(
                occurrence_id="before",
                document_position=TexDocumentPosition(1, 0),
                markdown_start=anchor_start,
                markdown_end=anchor_start + len(anchor_text),
            ),
        ),
        markdown_length=len(markdown),
    )

    decision = locate_with_page_hints(
        markdown,
        statement_text,
        kind="statement",
        compiled_page_indices=(2,),
        page_markdown_spans=page_spans,
        search_bound=bound,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
    )

    assert decision.accepted is not None
    assert decision.accepted.candidate.start == markdown.rindex(statement_text)


def test_inconsistent_page_hint_falls_back_to_the_monotonic_bound() -> None:
    statement_text = "A wrong compiled page hint must never suppress this theorem."
    markdown, page_spans = _paged_markdown(
        "The compiled hint points to unrelated content.",
        "Another nearby page is unrelated.",
        "The widened neighborhood is still unrelated.",
        "A final separator page remains unrelated.",
        statement_text,
    )
    anchor_end = page_spans[2].end
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="target",
        document_position=TexDocumentPosition(2, 0),
        anchors=(
            SourceOrderAnchor(
                occurrence_id="before",
                document_position=TexDocumentPosition(1, 0),
                markdown_start=page_spans[2].start,
                markdown_end=anchor_end,
            ),
        ),
        markdown_length=len(markdown),
    )

    decision = locate_with_page_hints(
        markdown,
        statement_text,
        kind="statement",
        compiled_page_indices=(0,),
        page_markdown_spans=page_spans,
        search_bound=bound,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
    )

    assert decision.accepted is not None
    assert decision.accepted.candidate.start == markdown.index(statement_text)


def test_disjoint_compiled_pages_do_not_search_the_unhinted_gap() -> None:
    statement_text = "Disjoint page hints must not include repeated middle content."
    markdown, page_spans = _paged_markdown(
        "The first hinted page has unrelated text.",
        "A nearby page is also unrelated.",
        "Unrelated gap page.",
        statement_text,
        "Another unrelated gap page.",
        "The second hinted neighborhood starts here.",
        statement_text,
    )
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="target",
        document_position=TexDocumentPosition(0, 0),
        anchors=(),
        markdown_length=len(markdown),
    )

    decision = locate_with_page_hints(
        markdown,
        statement_text,
        kind="statement",
        compiled_page_indices=(0, 6),
        page_markdown_spans=page_spans,
        search_bound=bound,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
    )

    assert decision.accepted is not None
    assert decision.accepted.candidate.start == markdown.rindex(statement_text)


def test_identical_matches_in_disjoint_hinted_windows_remain_ambiguous() -> None:
    statement_text = "Identical hinted candidates must retain the ambiguity gate."
    markdown, page_spans = _paged_markdown(
        statement_text,
        "Nearby unrelated prose.",
        "First gap page.",
        "Second gap page.",
        "Third gap page.",
        "Nearby prose for the second hint.",
        statement_text,
    )
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="target",
        document_position=TexDocumentPosition(0, 0),
        anchors=(),
        markdown_length=len(markdown),
    )

    decision = locate_with_page_hints(
        markdown,
        statement_text,
        kind="statement",
        compiled_page_indices=(0, 6),
        page_markdown_spans=page_spans,
        search_bound=bound,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
    )

    assert decision.accepted is None
    assert decision.reason == "ambiguous_tie"


def test_widened_search_retains_unchanged_windows_for_ambiguity() -> None:
    statement_text = "Widening one hinted interval must retain earlier tied candidates."
    markdown, all_page_spans = _paged_markdown(
        statement_text,
        statement_text,
        "This OCR page has no mapped block span.",
        "An unrelated gap page.",
        statement_text,
        "The second hint has nearby unrelated prose.",
        "The second hinted page is also unrelated.",
    )
    page_spans = tuple(span for span in all_page_spans if span.page_index != 2)
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="target",
        document_position=TexDocumentPosition(0, 0),
        anchors=(),
        markdown_length=len(markdown),
    )

    decision = locate_with_page_hints(
        markdown,
        statement_text,
        kind="statement",
        compiled_page_indices=(0, 6),
        page_markdown_spans=page_spans,
        search_bound=bound,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
    )

    assert decision.accepted is None
    assert decision.reason == "ambiguous_tie"


def test_excluded_statement_span_does_not_stop_proof_page_fallback() -> None:
    proof_text = "The proof follows from the exact bounded construction above."
    markdown, page_spans = _paged_markdown(
        proof_text,
        "The adjacent page contains unrelated prose.",
        proof_text,
    )
    bound = plan_source_order_search_bound(
        subject_kind="proof",
        subject_id="proof-1",
        document_position=TexDocumentPosition(1, 0),
        anchors=(),
        markdown_length=len(markdown),
    )

    decision = locate_with_page_hints(
        markdown,
        proof_text,
        kind="proof",
        compiled_page_indices=(0,),
        page_markdown_spans=page_spans,
        search_bound=bound,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
        excluded_spans=(TextSpan(page_spans[0].start, page_spans[0].end),),
    )

    assert decision.accepted is not None
    assert decision.accepted.candidate.start == markdown.rindex(proof_text)


def test_excluded_proof_fallback_preserves_zero_global_upper_bound() -> None:
    proof_text = "A zero upper constraint must prevent this proof search."
    markdown, page_spans = _paged_markdown(proof_text)
    bound = SourceOrderSearchBound(
        subject_kind="proof",
        subject_id="proof-1",
        lower_markdown_bound=0,
        upper_markdown_bound=len(markdown),
        kind="global",
        reason="order_conflict",
        following_anchor_id="after",
        global_candidate_upper_bound=0,
    )

    decision = locate_with_page_hints(
        markdown,
        proof_text,
        kind="proof",
        compiled_page_indices=(0,),
        page_markdown_spans=page_spans,
        search_bound=bound,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
        excluded_spans=(TextSpan(len(markdown) - 1, len(markdown)),),
    )

    assert decision.accepted is None


def test_proof_search_uses_the_same_page_window_policy() -> None:
    statement_text = "A unique theorem anchors the proof after this statement."
    proof_text = "Repeated proof content follows by a careful exact argument."
    markdown, page_spans = _paged_markdown(
        "Opening material.",
        statement_text,
        proof_text,
        "Several pages of unrelated intermediate discussion.",
        "One more unrelated page.",
        proof_text,
    )
    statement = tex_statement(0, statement_text)
    proof = replace(
        tex_proof(0, proof_text, owner_id=statement.tex_id),
        compiled_page_indices=(5,),
    )

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result((statement,), (proof,)),
        page_markdown_spans=page_spans,
    )

    proof_decision = result.canonical_proof_decisions[0]
    assert proof_decision.origin == "ocr_from_tex"
    assert proof_decision.markdown_start_offset == markdown.rindex(proof_text)
