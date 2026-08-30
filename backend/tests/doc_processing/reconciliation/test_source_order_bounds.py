from __future__ import annotations

from pathlib import Path

from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.location import locate_ocr_content
from doc_processing.reconciliation.source_order import (
    SourceOrderAnchor,
    plan_source_order_search_bound,
)
from doc_processing.tex_source.contracts import TexDocumentPosition
from doc_processing.tex_source.extraction import extract_tex_directory
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


def _anchor(
    identity: str,
    segment: int,
    start: int,
    end: int,
    *,
    source_occurrence: int = 0,
) -> SourceOrderAnchor:
    return SourceOrderAnchor(
        occurrence_id=identity,
        document_position=TexDocumentPosition(
            segment,
            0,
            source_occurrence=source_occurrence,
        ),
        markdown_start=start,
        markdown_end=end,
    )


def test_two_monotonic_anchors_produce_exact_two_sided_interval() -> None:
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="middle",
        document_position=TexDocumentPosition(2, 0),
        anchors=(_anchor("before", 1, 10, 20), _anchor("after", 3, 70, 80)),
        markdown_length=100,
    )

    assert bound.kind == "two_sided"
    assert (bound.lower_markdown_bound, bound.upper_markdown_bound) == (20, 70)
    assert (bound.preceding_anchor_id, bound.following_anchor_id) == (
        "before",
        "after",
    )


def test_one_anchor_produces_the_corresponding_one_sided_interval() -> None:
    preceding = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="later",
        document_position=TexDocumentPosition(2, 0),
        anchors=(_anchor("before", 1, 10, 20),),
        markdown_length=100,
    )
    following = plan_source_order_search_bound(
        subject_kind="proof",
        subject_id="earlier",
        document_position=TexDocumentPosition(0, 0),
        anchors=(_anchor("after", 1, 70, 80),),
        markdown_length=100,
    )

    assert preceding.kind == "preceding_only"
    assert (preceding.lower_markdown_bound, preceding.upper_markdown_bound) == (
        20,
        100,
    )
    assert following.kind == "following_only"
    assert (following.lower_markdown_bound, following.upper_markdown_bound) == (
        0,
        70,
    )


def test_overlapping_or_inverted_ocr_anchors_produce_no_hard_bound() -> None:
    query = "Inverted anchors must not admit this globally visible candidate."
    markdown = f"{query}{' ' * 140}"
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="middle",
        document_position=TexDocumentPosition(2, 0),
        anchors=(_anchor("before", 1, 100, 110), _anchor("after", 3, 70, 80)),
        markdown_length=len(markdown),
    )
    decision = locate_ocr_content(
        markdown,
        query,
        kind="statement",
        search_bound=bound,
    )

    assert bound.kind == "global"
    assert bound.reason == "order_conflict"
    assert (bound.lower_markdown_bound, bound.upper_markdown_bound) == (
        0,
        len(markdown),
    )
    assert bound.global_candidate_lower_bound == 110
    assert bound.global_candidate_upper_bound == 70
    assert decision.accepted is None


def test_distant_anchor_conflict_does_not_discard_nearest_monotonic_bracket() -> None:
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="middle",
        document_position=TexDocumentPosition(2, 0),
        anchors=(
            _anchor("before", 1, 10, 20),
            _anchor("after", 3, 70, 80),
            _anchor("later-conflict", 4, 30, 40),
        ),
        markdown_length=100,
    )

    assert bound.kind == "two_sided"
    assert (bound.lower_markdown_bound, bound.upper_markdown_bound) == (20, 70)
    assert (bound.preceding_anchor_id, bound.following_anchor_id) == (
        "before",
        "after",
    )


def test_repeated_source_occurrences_remain_distinct_order_anchors() -> None:
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="second-include-middle",
        document_position=TexDocumentPosition(5, 25, source_occurrence=1),
        anchors=(
            _anchor("first-include", 2, 5, 15, source_occurrence=0),
            _anchor("second-include-before", 5, 30, 40, source_occurrence=0),
            _anchor("second-include-after", 6, 80, 90, source_occurrence=1),
        ),
        markdown_length=120,
    )

    assert bound.kind == "two_sided"
    assert (bound.preceding_anchor_id, bound.following_anchor_id) == (
        "second-include-before",
        "second-include-after",
    )
    assert (bound.lower_markdown_bound, bound.upper_markdown_bound) == (40, 80)


def test_candidate_outside_two_trustworthy_anchors_is_not_considered() -> None:
    query = "unique bounded theorem content with stable exact tokens"
    markdown = f"{query}\n\nanchor before\n\nno match here\n\nanchor after"
    lower = markdown.index("no match")
    upper = markdown.index("anchor after")
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="middle",
        document_position=TexDocumentPosition(2, 0),
        anchors=(
            _anchor("before", 1, lower - 15, lower),
            _anchor("after", 3, upper, len(markdown)),
        ),
        markdown_length=len(markdown),
    )

    decision = locate_ocr_content(
        markdown,
        query,
        kind="statement",
        search_bound=bound,
    )

    assert bound.kind == "two_sided"
    assert decision.accepted is None


def test_no_anchors_allows_unique_global_candidate() -> None:
    query = "unique global theorem content with stable exact tokens"
    markdown = f"introductory prose\n\n{query}\n\nclosing prose"
    bound = plan_source_order_search_bound(
        subject_kind="statement",
        subject_id="only",
        document_position=TexDocumentPosition(4, 0),
        anchors=(),
        markdown_length=len(markdown),
    )

    decision = locate_ocr_content(
        markdown,
        query,
        kind="statement",
        search_bound=bound,
    )

    assert bound.kind == "global"
    assert bound.reason == "no_anchors"
    assert decision.accepted is not None
    assert (
        markdown[decision.accepted.candidate.start : decision.accepted.candidate.end]
        == query
    )


def test_located_standalone_tex_statement_anchors_the_next_statement_search() -> None:
    second = "Second standalone theorem has repeated stable visible content."
    first = "First standalone theorem provides a unique source-order anchor."
    markdown = f"{second}\n\n{first}\n\n{second}"
    first_statement = tex_statement(0, first)
    second_statement = tex_statement(1, second)

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result((first_statement, second_statement)),
    )

    locations = dict(result.statement_locations)
    assert locations[0].span.start == markdown.index(first)
    assert locations[1].span.start == markdown.rindex(second)
    second_search = next(
        decision
        for decision in result.source_order_search_decisions
        if decision.bound.subject_id == second_statement.tex_id
    )
    assert second_search.bound.kind == "preceding_only"
    assert second_search.bound.preceding_anchor_id == first_statement.tex_id


def test_nested_includes_use_expanded_occurrence_order_for_statement_bounds(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}\input{z-last-name}"
        r"\begin{theorem}Third visible theorem closes the document order.\end{theorem}"
        r"\end{document}",
        encoding="utf-8",
    )
    (tmp_path / "z-last-name.tex").write_text(
        r"\begin{theorem}First visible theorem begins in the first include.\end{theorem}"
        r"\input{a-first-name}",
        encoding="utf-8",
    )
    (tmp_path / "a-first-name.tex").write_text(
        r"\begin{theorem}Second visible theorem comes from the nested include.\end{theorem}",
        encoding="utf-8",
    )
    extraction = extract_tex_directory(tmp_path)
    projections = [
        extraction.statement_display_projections[row.tex_id].markdown
        for row in extraction.statements
    ]
    assert all(isinstance(text, str) for text in projections)
    bodies = [str(text) for text in projections]
    markdown = "\n\n".join(bodies)
    starts = [markdown.index(body) for body in bodies]

    result = reconcile_statements(
        [llm_statement(body, index) for index, body in enumerate(bodies)],
        markdown_text=markdown,
        tex_result=extraction,
        llm_spans={
            index: (starts[index], starts[index] + len(body))
            for index, body in enumerate(bodies)
        },
    )

    assert [row.span.source_file for row in extraction.statements] == [
        "z-last-name.tex",
        "a-first-name.tex",
        "main.tex",
    ]
    middle_search = next(
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_id == extraction.statements[1].tex_id
    )
    assert middle_search.bound.kind == "two_sided"
    assert middle_search.bound.preceding_anchor_id == extraction.statements[0].tex_id
    assert middle_search.bound.following_anchor_id == extraction.statements[2].tex_id


def test_file_included_twice_keeps_distinct_occurrences_and_search_brackets(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}\input{shared}\input{shared}\end{document}",
        encoding="utf-8",
    )
    (tmp_path / "shared.tex").write_text(
        r"\begin{theorem}Repeated included theorem has stable exact visible tokens."
        r"\end{theorem}",
        encoding="utf-8",
    )
    extraction = extract_tex_directory(tmp_path)
    assert len(extraction.statements) == 2
    first, second = extraction.statements
    assert first.document_position is not None and second.document_position is not None
    assert first.document_position.source_occurrence != (
        second.document_position.source_occurrence
    )
    body = extraction.statement_display_projections[first.tex_id].markdown
    assert isinstance(body, str)
    markdown = f"{body}\n\n{body}"
    second_start = len(body) + 2

    result = reconcile_statements(
        [llm_statement(body, 0), llm_statement(body, 1)],
        markdown_text=markdown,
        tex_result=extraction,
        llm_spans={0: (0, len(body)), 1: (second_start, len(markdown))},
    )

    assert [location.span.start for _, location in result.statement_locations] == [
        0,
        second_start,
    ]
    searches = {
        row.bound.subject_id: row.bound
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "statement"
    }
    assert searches[first.tex_id].kind == "following_only"
    assert searches[first.tex_id].following_anchor_id == second.tex_id
    assert searches[second.tex_id].kind == "preceding_only"
    assert searches[second.tex_id].preceding_anchor_id == first.tex_id


def test_tex_contains_llm_promotes_only_the_full_tex_span_as_following_anchor() -> None:
    first_body = "First theorem has stable exact content before the containing theorem."
    interior = "interior fragment with distinctive stable tokens"
    second_body = f"Opening authored context {interior} and closing authored context."
    markdown = f"{first_body}\n\n{second_body}"
    second_start = markdown.index(second_body)
    interior_start = markdown.index(interior)
    first = tex_statement(0, first_body)
    second = tex_statement(1, second_body)

    result = reconcile_statements(
        [llm_statement(interior, 0)],
        markdown_text=markdown,
        tex_result=tex_result((first, second)),
        llm_spans={0: (interior_start, interior_start + len(interior))},
    )

    searches = {
        row.bound.subject_id: row.bound
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "statement"
    }
    assert searches[first.tex_id].following_anchor_id == second.tex_id
    assert searches[first.tex_id].upper_markdown_bound == second_start
    assert result.statements[1]["statement"] == second_body


def test_tex_contains_llm_hint_cannot_attract_a_repeated_neighbor() -> None:
    neighbor_body = (
        "Repeated neighboring theorem has enough stable exact tokens to look valid."
    )
    interior = "Interior fragment identifies the larger containing theorem."
    containing_body = f"{neighbor_body} {interior} Closing authored context."
    interior_start = containing_body.index(interior)
    neighbor = tex_statement(0, neighbor_body)
    containing = tex_statement(1, containing_body)

    result = reconcile_statements(
        [llm_statement(interior, 0)],
        markdown_text=containing_body,
        tex_result=tex_result((neighbor, containing)),
        llm_spans={0: (interior_start, interior_start + len(interior))},
    )

    neighbor_search = next(
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_id == neighbor.tex_id
    )
    assert neighbor_search.bound.following_anchor_id == containing.tex_id
    assert neighbor_search.bound.upper_markdown_bound == 0
    assert neighbor_search.accepted is False
    assert result.statements[0]["statement"] == neighbor_body
    assert result.fragment_decisions[0].has_markdown is False
    assert result.fragment_decisions[1].markdown_start_offset == 0
    assert result.fragment_decisions[1].markdown_end_offset == len(containing_body)


def test_llm_contains_tex_promotes_only_the_strict_tex_end_as_preceding_anchor() -> (
    None
):
    first_body = "Strict theorem content has enough distinctive exact tokens."
    surrounding = f"Lead-in prose {first_body} trailing prose"
    second_body = "Following theorem has separate stable exact visible content."
    markdown = f"{surrounding}\n\n{second_body}"
    first_start = markdown.index(first_body)
    second_start = markdown.index(second_body)
    first = tex_statement(0, first_body)
    second = tex_statement(1, second_body)

    result = reconcile_statements(
        [llm_statement(surrounding, 0)],
        markdown_text=markdown,
        tex_result=tex_result((first, second)),
        llm_spans={0: (0, len(surrounding))},
    )

    searches = {
        row.bound.subject_id: row.bound
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "statement"
    }
    assert searches[second.tex_id].preceding_anchor_id == first.tex_id
    assert searches[second.tex_id].lower_markdown_bound == first_start + len(first_body)
    assert searches[second.tex_id].lower_markdown_bound < second_start
    assert result.statements[0]["statement"] == first_body


def test_partial_overlap_uses_strict_tex_anchor_without_unioning_source_ranges() -> (
    None
):
    words = [
        "alphaone",
        "betatwo",
        "gammathree",
        "deltafour",
        "epsilonfive",
        "zetasix",
        "etaseven",
        "thetaeight",
        "iotanine",
        "kappaten",
        "lambdaeleven",
        "mutwelve",
    ]
    first_body = "prior theorem with unique stable source order content"
    tex_body = " ".join(words[:10])
    llm_body = " ".join(words[2:])
    shared_body = " ".join(words)
    markdown = f"{first_body}\n\n{shared_body}"
    shared_start = markdown.index(shared_body)
    llm_start = markdown.index(words[2], shared_start)
    first = tex_statement(0, first_body)
    second = tex_statement(1, tex_body)

    result = reconcile_statements(
        [llm_statement(llm_body, 0)],
        markdown_text=markdown,
        tex_result=tex_result((first, second)),
        llm_spans={0: (llm_start, len(markdown))},
    )

    first_search = next(
        row.bound
        for row in result.source_order_search_decisions
        if row.bound.subject_id == first.tex_id
    )
    assert first_search.following_anchor_id == second.tex_id
    assert first_search.upper_markdown_bound == shared_start
    assert result.fragment_decisions[1].kind == "paired_overlap"
    assert result.statements[1]["statement"] == tex_body


def test_duplicate_tex_claims_preserve_search_bound_provenance() -> None:
    body = "Repeated strict TeX statement has enough stable exact content tokens."

    result = reconcile_statements(
        [],
        markdown_text=body,
        tex_result=tex_result((tex_statement(0, body), tex_statement(1, body))),
    )

    statement_searches = [
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "statement"
    ]
    assert result.statement_locations == ()
    assert all(not row.accepted for row in statement_searches)
    assert all(
        row.failure_reason == "ambiguous_duplicate_claim" for row in statement_searches
    )
    assert [row.bound.kind for row in statement_searches] == [
        "global",
        "preceding_only",
    ]
    assert statement_searches[1].bound.preceding_anchor_id == (
        statement_searches[0].bound.subject_id
    )


def test_duplicate_claim_invalidation_removes_transitive_dependent_anchor() -> None:
    repeated = "Repeated authored theorem has enough distinct stable exact tokens."
    dependent = "Later theorem has separate stable exact content for location."
    markdown = f"{repeated}\n\n{dependent}"
    statements = (
        tex_statement(0, repeated),
        tex_statement(1, repeated),
        tex_statement(2, dependent),
    )

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result(statements),
    )

    searches = {
        row.bound.subject_id: row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "statement"
    }
    assert result.statement_locations == ()
    assert searches[statements[0].tex_id].failure_reason == (
        "ambiguous_duplicate_claim"
    )
    assert searches[statements[1].tex_id].failure_reason == (
        "ambiguous_duplicate_claim"
    )
    assert searches[statements[2].tex_id].failure_reason == (
        "invalidated_anchor_dependency"
    )
    assert searches[statements[0].tex_id].bound.kind == "global"
    assert searches[statements[1].tex_id].bound.kind == "preceding_only"
    assert searches[statements[2].tex_id].bound.kind == "preceding_only"
    assert (
        searches[statements[1].tex_id].bound.preceding_anchor_id == statements[0].tex_id
    )
    assert (
        searches[statements[2].tex_id].bound.preceding_anchor_id == statements[0].tex_id
    )
