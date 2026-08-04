from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

import doc_processing.tex_source.display_projection as display_projection_module
import doc_processing.tex_source.extraction as tex_extraction_module
import doc_processing.tex_source.rendered_text as rendered_text_module
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
)
from doc_processing.extraction.statement_location import (
    StatementLocationRequest,
    StatementLocationWorkCounters,
    locate_statement_rows_joint,
)
from doc_processing.layout.artifacts.bbox_index import (
    build_document_statement_bbox_index,
    prepare_statement_bbox_windows,
)
from doc_processing.layout.resolution.matching import match_text_to_regions
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.references.prepared_tex_references import prepare_tex_reference_view
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_equation_evidence,
)
from doc_processing.tex_source import extract_tex_directory
from doc_processing.tex_source.display_projection import TexDisplayScopeWorkCounters
from doc_processing.tex_source.latex_parser.statement_extraction import (
    StatementParserWorkCounters,
)


FIXTURE_ROOT = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "search_refactor_work_count"
    / "source"
)


def _result_snapshot(result: Any) -> tuple[object, ...]:
    return (
        result.reachable_files,
        tuple(
            (
                statement.tex_id,
                statement.canonical_type,
                statement.latex_label,
                result.statement_display_projections[statement.tex_id].status,
                result.statement_display_projections[statement.tex_id].markdown,
            )
            for statement in result.statements
        ),
        tuple(
            (
                proof.proof_id,
                proof.ownership.status,
                proof.ownership.method,
                proof.ownership.owner_statement_id,
            )
            for proof in result.proof_candidates
        ),
        tuple(
            (
                mention.owner_kind,
                mention.command,
                mention.labels,
                mention.resolution_status,
                mention.target_ids,
            )
            for mention in result.reference_mentions
        ),
    )


def _instrumented_tex_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, dict[str, object]]:
    parser_counts = StatementParserWorkCounters()
    display_counts = TexDisplayScopeWorkCounters()
    source_structural_scans = 0
    rendered_projection_builds = 0

    original_parse = tex_extraction_module.parse_statement_facts
    original_scan = tex_extraction_module.scan_latex_document
    original_display = display_projection_module.build_tex_statement_display_projections
    original_rendered = rendered_text_module.build_rendered_tex_matching_projection

    def counted_parse(*args: Any, **kwargs: Any) -> Any:
        kwargs["work_counters"] = parser_counts
        return original_parse(*args, **kwargs)

    def counted_scan(*args: Any, **kwargs: Any) -> Any:
        nonlocal source_structural_scans
        source_structural_scans += 1
        return original_scan(*args, **kwargs)

    def counted_display(*args: Any, **kwargs: Any) -> Any:
        kwargs["work_counters"] = display_counts
        return original_display(*args, **kwargs)

    def counted_rendered(*args: Any, **kwargs: Any) -> Any:
        nonlocal rendered_projection_builds
        rendered_projection_builds += 1
        return original_rendered(*args, **kwargs)

    monkeypatch.setattr(tex_extraction_module, "parse_statement_facts", counted_parse)
    monkeypatch.setattr(tex_extraction_module, "scan_latex_document", counted_scan)
    monkeypatch.setattr(
        display_projection_module,
        "build_tex_statement_display_projections",
        counted_display,
    )
    monkeypatch.setattr(
        rendered_text_module,
        "build_rendered_tex_matching_projection",
        counted_rendered,
    )

    result = extract_tex_directory(FIXTURE_ROOT)
    return result, {
        "tex_source_structural_scans": source_structural_scans,
        "rendered_projection_builds": rendered_projection_builds,
        "parser": asdict(parser_counts),
        "display_scope": asdict(display_counts),
    }


def _ocr_block(index: int, content: str) -> dict[str, object]:
    top = 10 + index * 75
    bottom = top + 60
    return {
        "index": index,
        "label": "text",
        "native_label": "paragraph",
        "bbox_2d": [20, top, 980, bottom],
        "polygon": [[20, top], [980, top], [980, bottom], [20, bottom]],
        "content": content,
    }


def test_representative_search_refactor_work_counts_are_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lock output parity and prepare-once work without wall-clock assertions."""

    with monkeypatch.context() as instrumentation:
        result, tex_counts = _instrumented_tex_extraction(instrumentation)
    repeated_result = extract_tex_directory(FIXTURE_ROOT)

    assert _result_snapshot(result) == _result_snapshot(repeated_result)
    assert result.reachable_files == ("main.tex", "part-a.tex", "part-b.tex")
    assert len(result.statements) == 12
    assert len(result.proof_candidates) == 1
    assert result.proof_candidates[0].ownership.status == "resolved"
    assert result.proof_candidates[0].ownership.method == "exact_source_label"
    assert result.proof_candidates[0].ownership.owner_statement_id == "tex-statement-8"
    assert [mention.command for mention in result.reference_mentions].count(
        "eqref"
    ) == 3
    assert (
        sum(statement.latex_label == "thm:duplicate" for statement in result.statements)
        == 2
    )

    assert tex_counts == {
        "tex_source_structural_scans": 3,
        "rendered_projection_builds": 1,
        "parser": {
            "blocked_position_queries": 13,
            "blocked_overlap_queries": 24,
            "blocked_spans_visited": 1,
            "proof_successor_queries": 12,
            "statement_successor_queries": 0,
        },
        "display_scope": {
            "scope_preparations": 1,
            "definition_collection_scans": 1,
            "source_structural_scans": 1,
            "active_definition_queries": 12,
        },
    }

    reconciled_statements = [
        {
            "index": index,
            "type": statement.canonical_type,
            "author_label": statement.display_number or statement.latex_label,
            "system_number": str(index + 1),
            "inferred": False,
            "statement": result.statement_display_projections[
                statement.tex_id
            ].markdown,
            "proof": None,
            "equations": [],
            "references": (
                [
                    {
                        "raw": "eq:energy",
                        "kind": "equation",
                        "equation_reference": True,
                        "equation_labels": ["eq:energy"],
                    }
                ]
                if index in {2, 9}
                else []
            ),
        }
        for index, statement in enumerate(result.statements)
    ]
    reconciliation = ReconciliationResult(
        statements=tuple(reconciled_statements),  # type: ignore[arg-type]
        statement_text_origins=("tex",) * len(reconciled_statements),
        tex_to_final_index=tuple(
            (index, index) for index in range(len(reconciled_statements))
        ),
        link_decisions=(),
        body_repair_decisions=(),
        proof_decisions=(),
    )
    reference_view = prepare_tex_reference_view(
        tex_result=result,
        reconciliation=reconciliation,
    )
    equation_decisions = project_reconciled_tex_equation_evidence(
        reconciled_statements,
        tex_result=result,
        reconciliation=reconciliation,
        prepared_view=reference_view,
    )
    assert len(equation_decisions) == 3
    assert asdict(reference_view.work) == {
        "mention_sorts": 1,
        "statement_map_builds": 1,
        "proof_map_builds": 1,
        "reconciliation_map_builds": 1,
        "target_map_builds": 1,
        "equation_reference_sources_prepared": 2,
        "equation_references_normalized": 2,
    }

    statement_texts = [
        result.statement_display_projections[statement.tex_id].markdown
        for statement in result.statements
    ]
    assert all(isinstance(text, str) and text for text in statement_texts)
    exact_texts = [text for text in statement_texts if isinstance(text, str)]
    markdown = "\n\n".join(exact_texts)
    search_context = PreparedStatementSearchContext()
    location_counts = StatementLocationWorkCounters()
    located = locate_statement_rows_joint(
        [StatementLocationRequest(text, None) for text in exact_texts],
        document_markdown=markdown,
        search_context=search_context,
        work_counters=location_counts,
    )

    assert all(row.canonical_location is not None for row in located)
    assert asdict(search_context.counters) == {
        "scope_preparations": 1,
        "query_preparations": 12,
        "bounded_projection_queries": 12,
        "bounded_token_queries": 12,
    }
    assert asdict(location_counts) == {
        "light_exact_queries": 12,
        "token_exact_queries": 0,
        "structural_queries": 0,
        "fuzzy_queries": 0,
        "semi_global_alignments": 0,
    }

    bbox_index = build_document_statement_bbox_index(
        "search-refactor-work-count",
        [[_ocr_block(index, text) for index, text in enumerate(exact_texts)]],
    )
    preparation_snapshot = asdict(bbox_index["statement_window_counts"])
    assert preparation_snapshot == {
        "block_normalizations": 12,
        "window_normalizations": 45,
        "prepared_windows": 57,
    }

    page_meta = {0: {"width": 612.0, "height": 792.0}}
    for index, text in enumerate(exact_texts):
        regions = match_text_to_regions(
            text,
            bbox_index,
            max_block_span=6,
            topk=1,
            page_meta=page_meta,
        )
        assert any(region["global_block_index"] == index for region in regions)

    prepare_statement_bbox_windows(bbox_index, max_block_span=6)
    assert asdict(bbox_index["statement_window_counts"]) == preparation_snapshot
