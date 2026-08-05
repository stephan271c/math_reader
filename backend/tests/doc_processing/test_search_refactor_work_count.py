from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pytest

import doc_processing.extraction.region_enrichment as region_enrichment_module
import doc_processing.extraction.statement_pipeline as statement_pipeline_module
import doc_processing.references.resolver as reference_resolver_module
import doc_processing.tex_source.display_projection as display_projection_module
import doc_processing.tex_source.extraction as tex_extraction_module
import doc_processing.tex_source.rendered_text as rendered_text_module
from app.statement_index.builder import (
    StatementIndexInput,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.proof_assignment import proof_candidate_hazard_spans
from doc_processing.extraction.statement_location import StatementLocationWorkCounters
from doc_processing.extraction.statement_pipeline import (
    run_post_extraction_pipeline_async,
)
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
)
from doc_processing.tex_source import extract_tex_directory
from doc_processing.tex_source.display_projection import TexDisplayScopeWorkCounters
from doc_processing.tex_source.latex_parser.statement_extraction import (
    StatementParserWorkCounters,
)
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _build_pdf,
    _ocr_block,
    build_test_extraction_stage_result,
)


FIXTURE_ROOT = (
    Path(__file__).resolve().parents[1] / "fixtures" / "search_refactor_work_count"
)
SOURCE_ROOT = FIXTURE_ROOT / "source"
GOLDEN_PATH = FIXTURE_ROOT / "golden.json"
CHUNK_LIMIT = 600


def _load_fixture() -> tuple[str, list[dict[str, Any]]]:
    markdown = (FIXTURE_ROOT / "document.md").read_text(encoding="utf-8")
    extraction_parts = json.loads(
        (FIXTURE_ROOT / "extraction_parts.json").read_text(encoding="utf-8")
    )
    assert isinstance(extraction_parts, list)
    return markdown, extraction_parts


def _instrumented_tex_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, dict[str, object]]:
    parser_counts = StatementParserWorkCounters()
    display_counts = TexDisplayScopeWorkCounters()
    source_structural_scans = 0
    rendered_projection_builds = 0

    original_parse = tex_extraction_module.parse_statement_facts
    original_scan = tex_extraction_module.scan_latex_document
    original_display = display_projection_module.build_tex_display_projections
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
        "build_tex_display_projections",
        counted_display,
    )
    monkeypatch.setattr(
        rendered_text_module,
        "build_rendered_tex_matching_projection",
        counted_rendered,
    )

    result = extract_tex_directory(SOURCE_ROOT)
    return result, {
        "tex_source_structural_scans": source_structural_scans,
        "rendered_projection_builds": rendered_projection_builds,
        "parser": asdict(parser_counts),
        "display_scope": asdict(display_counts),
    }


def _layout_context(markdown: str) -> Any:
    first = "The first exact statement has a stable source surface."
    barrier = "The intervening lemma blocks proof ownership from crossing it."
    proof = "The preceding proof establishes the early phase conclusion."
    future = "The early phase conclusion is owned by the bounded preceding proof."
    late = "The late phase conclusion remains an ordinary exact statement."
    reference = (
        "By Theorem~\\ref{thm:future} and again Theorem~\\ref{thm:future}, the\n"
        "equation~\\eqref{eq:energy} supplies the final reference conclusion."
    )
    block_texts = [
        late[:34],
        late[34:],
        "(1) E = m c^2",
    ]
    aligned_texts = [first, barrier, proof, future, reference]
    source_pdf = _build_pdf(
        [f"layout line {index}" for index in range(len(aligned_texts))]
    )
    pdf_line_index = build_pdf_line_index(source_pdf)
    alignment = SelectionAlignmentIndex(
        lines=tuple(
            AlignmentLineReadModel(
                global_line_index=line.global_line_index,
                page_index=line.page_index,
                block_index=line.block_index,
                line_index=line.line_index,
                bbox_2d=tuple(line.bbox_2d.to_list()),
                text=text,
                text_excerpt=text,
                markdown_fragments=(
                    AlignmentFragmentReadModel(
                        text=None,
                        markdown_start=markdown.index(text),
                        markdown_end=markdown.index(text) + len(text),
                        sentence_indices=(),
                    ),
                ),
                match_modes=("direct",),
            )
            for text, line in zip(aligned_texts, pdf_line_index.lines, strict=True)
        )
    )
    blocks = [
        _ocr_block(
            index,
            text,
            bbox_2d=[20, 20 + index * 65, 980, 70 + index * 65],
        )
        for index, text in enumerate(block_texts)
    ]
    return build_document_layout_context(
        document_id="search-refactor-parity",
        markdown_text=markdown,
        ocr_blocks=[blocks],
        pdf_line_index=pdf_line_index,
        alignment_index=alignment,
    )


def _rag_records(
    app_statements: AppResolvedStatements,
    *,
    markdown: str,
) -> list[Any]:
    from app.statement_index.schemas import RAGStatementSourceRecord

    drafts = link_statement_graph(
        build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements=app_statements,
                ocr_markdown=markdown,
            )
        )
    )
    return [
        RAGStatementSourceRecord(
            statement_index=row.statement_index,
            statement_type=row.statement_type,
            author_label=row.author_label,
            system_number=row.system_number,
            statement_text=row.statement_text,
            statement_text_origin=row.statement_text_origin,
            markdown_start_offset=row.markdown_start_offset,
            markdown_end_offset=row.markdown_end_offset,
            pdf_regions=row.pdf_regions,
            proof_markdown_start_offset=row.proof_markdown_start_offset,
            proof_markdown_end_offset=row.proof_markdown_end_offset,
            proof_pdf_regions=row.proof_pdf_regions,
        )
        for row in drafts
    ]


def _region_snapshot(regions: object) -> list[dict[str, object]]:
    if not isinstance(regions, list):
        return []
    output: list[dict[str, object]] = []
    for region in regions:
        if not isinstance(region, dict):
            continue
        item: dict[str, object] = {}
        for key in (
            "page_index",
            "block_index",
            "global_block_index",
            "line_index",
            "global_line_index",
            "coordinate_space",
            "match_mode",
        ):
            if key in region:
                item[key] = region[key]
        bbox = region.get("bbox_2d")
        if isinstance(bbox, list):
            item["bbox_2d"] = [round(float(value), 3) for value in bbox]
        output.append(item)
    return output


def _text_identity(value: object) -> dict[str, object] | None:
    if not isinstance(value, str):
        return None
    return {
        "length": len(value),
        "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
    }


def _target_identity_snapshot(identity: object) -> dict[str, object] | None:
    if not isinstance(identity, dict):
        return None
    keys = ("provenance", "semantic_id", "source_label", "target_id")
    return {key: identity[key] for key in keys if key in identity}


def _reference_snapshot(references: object) -> list[dict[str, object]]:
    if not isinstance(references, list):
        return []
    keys = (
        "kind",
        "target",
        "resolved_index",
        "resolved_type",
        "resolution_method",
        "analysis_status",
        "equation_reference",
        "equation_labels",
        "tex_mention_id",
        "equation_target_id",
        "equation_target_label",
    )
    output: list[dict[str, object]] = []
    for reference in references:
        if not isinstance(reference, dict):
            continue
        item = {key: reference[key] for key in keys if key in reference}
        item["raw_identity"] = _text_identity(reference.get("raw"))
        equation_link = reference.get("equation_link")
        if isinstance(equation_link, dict):
            semantic = equation_link.get("semantic_resolution")
            geometry = equation_link.get("geometry_resolution")
            item["equation_link"] = {
                "status": equation_link.get("status"),
                "semantic": (
                    {
                        "status": semantic.get("status"),
                        "method": semantic.get("method"),
                        "target_identity": _target_identity_snapshot(
                            semantic.get("target_identity")
                        ),
                    }
                    if isinstance(semantic, dict)
                    else None
                ),
                "geometry": (
                    {
                        "status": geometry.get("status"),
                        "method": geometry.get("method"),
                        "exactness": geometry.get("exactness"),
                    }
                    if isinstance(geometry, dict)
                    else None
                ),
            }
        output.append(item)
    return output


def _used_by_snapshot(usages: object) -> list[dict[str, object]]:
    if not isinstance(usages, list):
        return []
    return [
        {
            "statement_index": usage.get("statement_index"),
            "references": _reference_snapshot(usage.get("references")),
        }
        for usage in usages
        if isinstance(usage, dict)
    ]


def _reconciliation_snapshot(summary: object) -> object:
    if not isinstance(summary, dict):
        return None
    keys = (
        "link_counts",
        "proof_counts",
        "body_repair_counts",
        "merged_row_recovery_counts",
        "reference_projection_totals",
        "reference_projection_outcome",
    )
    return {key: summary[key] for key in keys if key in summary}


def _location_snapshot(location: object) -> object:
    if not isinstance(location, dict):
        return None
    atoms = location.get("atoms")
    if not isinstance(atoms, list):
        return None
    return [
        {
            "anomalies": atom.get("anomalies"),
            "atomic_chunk_protection": atom.get("atomic_chunk_protection"),
            "boundary_evidence": atom.get("boundary_evidence"),
            "candidate_truncated": atom.get("candidate_truncated"),
            "canonical": atom.get("canonical"),
            "fragment_shape": atom.get("fragment_shape"),
            "method": atom.get("method"),
            "source_kind": atom.get("source_kind"),
            "source_order": atom.get("source_order"),
            "span": atom.get("span"),
            "tie_count": atom.get("tie_count"),
        }
        for atom in atoms
        if isinstance(atom, dict)
    ]


def _semantic_snapshot(run: dict[str, Any]) -> dict[str, object]:
    tex_result = run["tex_result"]
    structural = run["structural"]
    payload = run["payload"]
    statements = payload["resolved_statements"]["statements"]
    rag = run["rag"]
    return {
        "tex": {
            "reachable_files": list(tex_result.reachable_files),
            "statements": [
                {
                    "tex_id": statement.tex_id,
                    "type": statement.canonical_type,
                    "label": statement.latex_label,
                    "projection_status": tex_result.statement_display_projections[
                        statement.tex_id
                    ].status,
                    "projection_identity": _text_identity(
                        tex_result.statement_display_projections[
                            statement.tex_id
                        ].markdown
                    ),
                }
                for statement in tex_result.statements
            ],
            "mentions": [
                {
                    "mention_id": mention.mention_id,
                    "owner_kind": mention.owner_kind,
                    "owner_id": mention.owner_id,
                    "command": mention.command,
                    "labels": list(mention.labels),
                    "status": mention.resolution_status,
                    "target_ids": list(mention.target_ids),
                }
                for mention in tex_result.reference_mentions
            ],
        },
        "statements": [
            {
                "index": statement.get("index"),
                "type": statement.get("type"),
                "author_label": statement.get("author_label"),
                "system_number": statement.get("system_number"),
                "statement_identity": _text_identity(statement.get("statement")),
                "origin": statement.get("statement_text_origin"),
                "proof_identity": _text_identity(statement.get("proof")),
                "statement_offsets": [
                    statement.get("markdown_start_offset"),
                    statement.get("markdown_end_offset"),
                ],
                "proof_offsets": [
                    statement.get("proof_markdown_start_offset"),
                    statement.get("proof_markdown_end_offset"),
                ],
                "statement_regions": _region_snapshot(statement.get("pdf_regions")),
                "statement_lines": _region_snapshot(statement.get("line_regions")),
                "proof_regions": _region_snapshot(statement.get("proof_pdf_regions")),
                "statement_location": _location_snapshot(
                    statement.get("statement_location")
                ),
                "proof_location": _location_snapshot(statement.get("proof_location")),
                "equations": statement.get("equations"),
                "references": _reference_snapshot(statement.get("references")),
                "used_by": _used_by_snapshot(statement.get("used_by")),
            }
            for statement in statements
        ],
        "proof_decisions": [
            {
                "proof_id": decision.proof_id,
                "owner_tex_id": decision.owner_tex_id,
                "ownership_method": decision.ownership_method,
                "decision": decision.decision,
                "owner_final_index": decision.owner_final_index,
                "location_method": decision.location_method,
                "offsets": [
                    decision.markdown_start_offset,
                    decision.markdown_end_offset,
                ],
                "reason": decision.reason,
            }
            for decision in structural.reconciliation.proof_decisions
        ],
        "row_location_evidence": [
            {
                "final_index": index,
                "abstention_reason": result.abstention_reason,
                "method": result.location.location_method,
                "tie_count": result.location.tie_count,
                "alternatives": [
                    [item.start, item.end, item.method]
                    for item in result.location.alternatives
                ],
                "proof_occurrences": [
                    list(span)
                    for span in proof_candidate_hazard_spans(
                        result.proof_candidate_result
                    )
                ],
            }
            for index, result in sorted(structural.statement_location_results.items())
        ],
        "rag": [
            {
                "chunk_id": chunk["chunk_id"],
                "source_offsets": chunk["source_offsets"],
                "statement_indices": chunk["statement_indices"],
                "page_indices": chunk["page_indices"],
            }
            for chunk in rag.chunks
        ],
        "summary": {
            "publication_outcome": payload["enrichment"]["publication_outcome"],
            "statement_span_counts": payload["enrichment"]["statement_span_counts"],
            "proof_span_counts": payload["enrichment"]["proof_span_counts"],
            "reconciliation": _reconciliation_snapshot(
                payload["resolved_statements"]["summary"]["reconciliation"]
            ),
            "rag_statement_span_validation": {
                key: value
                for key, value in (
                    rag.statement_span_validation.to_manifest_metadata()
                ).items()
                if key != "skipped_examples"
            },
        },
    }


async def _run_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    publication_mutator: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    markdown, extraction_parts = _load_fixture()
    tex_result, tex_work = _instrumented_tex_extraction(monkeypatch)
    layout_context = _layout_context(markdown)
    bbox_after_construction = asdict(
        layout_context.bbox_index["statement_window_counts"]
    )
    aligned_text = "The first exact statement has a stable source surface."
    aligned_start = markdown.index(aligned_text)
    aligned_probe = layout_context.region_resolver.resolve_regions_for_span(
        aligned_start,
        aligned_start + len(aligned_text),
        fallback_text=aligned_text,
        max_block_span=6,
        topk=1,
    )
    assert aligned_probe.pdf_region_source == "alignment"
    bbox_after_alignment_probe = asdict(
        layout_context.bbox_index["statement_window_counts"]
    )
    location_work = StatementLocationWorkCounters()
    captured: dict[str, Any] = {}
    graph_copies = 0
    resolution_contexts: list[Any] = []

    original_locator = region_enrichment_module.locate_statement_rows_joint
    original_structural = statement_pipeline_module.run_structural_reconciliation_stage
    original_base = statement_pipeline_module.run_base_reference_graph_stage
    original_publication = statement_pipeline_module.run_statement_publication_stage
    original_context = reference_resolver_module.ResolutionContext

    def counted_locator(*args: Any, **kwargs: Any) -> Any:
        kwargs["work_counters"] = location_work
        return original_locator(*args, **kwargs)

    def capture_structural(*args: Any, **kwargs: Any) -> Any:
        result = original_structural(*args, **kwargs)
        captured["structural"] = result
        return result

    def capture_base(*args: Any, **kwargs: Any) -> Any:
        result = original_base(*args, **kwargs)
        captured["base"] = result
        return result

    def capture_publication(*args: Any, **kwargs: Any) -> Any:
        result = original_publication(*args, **kwargs)
        if publication_mutator is None:
            return result
        mutated = deepcopy(result.resolved_statements)
        publication_mutator(mutated)
        return replace(result, resolved_statements=mutated)

    def capture_context(*args: Any, **kwargs: Any) -> Any:
        result = original_context(*args, **kwargs)
        resolution_contexts.append(result)
        return result

    monkeypatch.setattr(
        region_enrichment_module, "locate_statement_rows_joint", counted_locator
    )
    monkeypatch.setattr(
        statement_pipeline_module,
        "run_structural_reconciliation_stage",
        capture_structural,
    )
    monkeypatch.setattr(
        statement_pipeline_module, "run_base_reference_graph_stage", capture_base
    )
    monkeypatch.setattr(
        statement_pipeline_module,
        "run_statement_publication_stage",
        capture_publication,
    )
    monkeypatch.setattr(reference_resolver_module, "ResolutionContext", capture_context)

    from doc_processing.references.resolved_graph import ResolvedReferenceGraph

    original_owned_copy = ResolvedReferenceGraph.owned_copy

    def counted_owned_copy(self: Any) -> Any:
        nonlocal graph_copies
        graph_copies += 1
        return original_owned_copy(self)

    monkeypatch.setattr(ResolvedReferenceGraph, "owned_copy", counted_owned_copy)

    pipeline_result = await run_post_extraction_pipeline_async(
        document_id="search-refactor-parity",
        markdown_text=markdown,
        layout_context=layout_context,
        config=StatementPipelineConfig(extraction_chunk_limit=CHUNK_LIMIT),
        extraction=build_test_extraction_stage_result(
            markdown,
            extraction_parts,
            chunk_limit=CHUNK_LIMIT,
        ),
        tex_result=tex_result,
    )
    payload = pipeline_result.to_payload()
    app_statements = AppResolvedStatements.from_pipeline_payload(
        payload["resolved_statements"]
    )
    before_rag_windows = asdict(layout_context.bbox_index["statement_window_counts"])
    rag = run_rag_chunking(
        markdown_text=markdown,
        statement_records=_rag_records(app_statements, markdown=markdown),
        layout_context=layout_context,
        config=RAGChunkingConfig(max_chars=260, min_chunk_chars=0),
    )
    after_rag_windows = asdict(layout_context.bbox_index["statement_window_counts"])
    base = captured["base"]
    search_context = captured["structural"].statement_search_context
    resolution_work = (
        {
            "absolute": asdict(resolution_contexts[0].absolute_reference_work_counts),
            "ocr_ownership": asdict(resolution_contexts[0].bbox_ownership_counts),
        }
        if resolution_contexts
        else {}
    )
    return {
        "payload": payload,
        "tex_result": tex_result,
        "structural": captured["structural"],
        "rag": rag,
        "work": {
            "tex": tex_work,
            "statement_preparation": asdict(search_context.counters),
            "statement_location": asdict(location_work),
            "tex_references": asdict(base.tex_reference_view.work),
            "reference_resolution": resolution_work,
            "graph_copies": graph_copies,
            "bbox_after_construction": bbox_after_construction,
            "bbox_after_alignment_probe": bbox_after_alignment_probe,
            "bbox_before_rag": before_rag_windows,
            "bbox_after_rag": after_rag_windows,
        },
    }


async def test_representative_production_pipeline_matches_reviewed_golden_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    with monkeypatch.context() as first_patch:
        first = await _run_fixture(first_patch)
    with monkeypatch.context() as second_patch:
        second = await _run_fixture(second_patch)

    first_snapshot = _semantic_snapshot(first)
    assert first_snapshot == golden
    assert _semantic_snapshot(second) == golden

    statements = first_snapshot["statements"]
    assert sum(row["statement_offsets"] == [None, None] for row in statements) == 2
    assert first_snapshot["tex"]["reachable_files"] == [
        "main.tex",
        "part-a.tex",
        "part-b.tex",
    ]
    assert [row["projection_identity"] for row in first_snapshot["tex"]["statements"]][
        2:4
    ] == [
        {
            "length": 67,
            "sha256": "8dcd07a10850f6ab0aba82bae319355c0ced0124a1018075b58ebba1b28c12f7",
        },
        {
            "length": 62,
            "sha256": "189c68ed42541f4ded885c003c9ce040edd08a001633a14d7072ce2af9359664",
        },
    ]
    assert (
        sum(
            row["label"] == "thm:duplicate"
            for row in first_snapshot["tex"]["statements"]
        )
        == 2
    )
    assert statements[2]["proof_offsets"][1] < statements[2]["statement_offsets"][0]
    assert statements[0]["proof_offsets"] == [132, 211]
    [first_statement_atom] = statements[0]["statement_location"]
    assert first_statement_atom["source_kind"] == "statement"
    assert first_statement_atom["canonical"] is True
    assert first_statement_atom["span"] == {
        "start_offset": 12,
        "end_offset": 66,
    }
    [first_proof_atom] = statements[0]["proof_location"]
    assert first_proof_atom["source_kind"] == "proof"
    assert first_proof_atom["canonical"] is True
    assert statements[3]["statement_location"] == []
    assert statements[4]["statement_location"] == []
    assert first_snapshot["rag"][0]["source_offsets"]["end"] == 130
    assert first_snapshot["rag"][1]["source_offsets"]["start"] == 132
    row_evidence = first_snapshot["row_location_evidence"]
    assert row_evidence[3]["tie_count"] == 2
    assert row_evidence[4]["tie_count"] == 1
    totals = first_snapshot["summary"]["reconciliation"]["reference_projection_totals"]
    assert totals["corroborated_existing_edges"] == 2
    assert totals["equation_targets_retained"] == 1
    assert totals["self_targets_dropped"] == 1
    assert {
        key: totals[key]
        for key in (
            "custom_references_retained",
            "custom_references_skipped",
            "represented_custom_targets",
            "unrepresented_custom_targets",
            "neutral_type_projections",
            "genuine_non_statement_targets",
            "non_math_targets",
            "bibliography_targets",
            "figure_targets",
            "item_targets",
            "label_targets",
            "section_targets",
            "table_targets",
        )
    } == {
        "custom_references_retained": 0,
        "custom_references_skipped": 0,
        "represented_custom_targets": 0,
        "unrepresented_custom_targets": 0,
        "neutral_type_projections": 0,
        "genuine_non_statement_targets": 0,
        "non_math_targets": 0,
        "bibliography_targets": 0,
        "figure_targets": 0,
        "item_targets": 0,
        "label_targets": 0,
        "section_targets": 0,
        "table_targets": 0,
    }
    proof_counts = first_snapshot["summary"]["reconciliation"]["proof_counts"]
    assert {
        key: proof_counts[key]
        for key in (
            "structural_owned",
            "exact_label_owned",
            "ocr_text",
            "tex_text",
            "llm_text",
            "location_abstained",
        )
    } == {
        "structural_owned": 0,
        "exact_label_owned": 1,
        "ocr_text": 0,
        "tex_text": 0,
        "llm_text": 1,
        "location_abstained": 1,
    }
    owned_indices = {
        index for chunk in first_snapshot["rag"] for index in chunk["statement_indices"]
    }
    assert owned_indices.isdisjoint({3, 4})


def _mutate_reference(payload: dict[str, Any]) -> None:
    statements = payload["statements"]
    source = next(row for row in statements if row.get("references"))
    source["references"][0]["resolved_index"] = 1


def _mutate_geometry(payload: dict[str, Any]) -> None:
    statements = payload["statements"]
    source = next(row for row in statements if row.get("pdf_regions"))
    source["pdf_regions"][0]["page_index"] = 999


@pytest.mark.parametrize("mutator", [_mutate_reference, _mutate_geometry])
async def test_reviewed_golden_detects_reference_and_geometry_mutations(
    monkeypatch: pytest.MonkeyPatch,
    mutator: Callable[[dict[str, Any]], None],
) -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    run = await _run_fixture(monkeypatch, publication_mutator=mutator)
    assert _semantic_snapshot(run) != golden


async def test_representative_search_work_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = await _run_fixture(monkeypatch)
    work = run["work"]

    assert work["tex"]["tex_source_structural_scans"] == 3
    assert work["tex"]["rendered_projection_builds"] == 1
    assert work["tex"]["display_scope"]["scope_preparations"] == 1
    assert work["tex"]["display_scope"]["definition_collection_scans"] == 1
    assert work["statement_location"]["semi_global_alignments"] == 0
    assert work["tex_references"]["mention_sorts"] == 1
    assert work["tex_references"]["target_map_builds"] == 1
    assert work["graph_copies"] == 1
    assert work["bbox_after_construction"] == work["bbox_after_alignment_probe"]
    assert work["bbox_after_construction"]["window_normalizations"] == 0
    assert work["bbox_after_construction"]["prepared_windows"] == 0
    assert work["bbox_before_rag"] == work["bbox_after_rag"]
    assert work["bbox_before_rag"]["window_normalizations"] > 0
    assert work["bbox_before_rag"]["prepared_windows"] > 0
