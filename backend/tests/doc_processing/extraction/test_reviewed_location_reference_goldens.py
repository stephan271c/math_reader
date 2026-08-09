from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random

import pytest

from doc_processing.extraction.prepared_statement_search import (
    extraction_part_source_scope,
)
from doc_processing.extraction.statement_location import (
    StatementLocationRequest,
    locate_statement_rows_joint,
)
from doc_processing.references.resolved_graph import ResolvedReferenceGraph
from doc_processing.references.resolver import resolve_references


_GOLDEN_PATH = (
    Path(__file__).parents[2]
    / "fixtures"
    / "extraction_reference"
    / "reviewed_synthetic_goldens.json"
)


def _golden() -> dict[str, object]:
    return json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))


def _scope(markdown: str):
    return extraction_part_source_scope(
        part_name="reviewed_synthetic.json",
        source_chunk_id="reviewed-synthetic",
        raw_text=markdown,
        document_start=0,
        document_end=len(markdown),
        document_markdown=markdown,
    )


def test_reviewed_synthetic_golden_has_exact_statement_proof_and_edge_facts() -> (
    None
):
    golden = _golden()
    markdown = golden["markdown"]
    statements = golden["statements"]
    assert isinstance(markdown, str)
    assert isinstance(statements, list)
    scope = _scope(markdown)

    located = locate_statement_rows_joint(
        [
            StatementLocationRequest(
                statement["statement"],
                scope,
                statement["proof"],
            )
            for statement in statements
        ],
        document_markdown=markdown,
    )

    assert [list(row.location.document_span or ()) for row in located] == [
        statement["statement_span"] for statement in statements
    ]
    assert [
        None
        if row.proof_location is None or row.proof_location.document_span is None
        else list(row.proof_location.document_span)
        for row in located
    ] == [statement["proof_span"] for statement in statements]

    resolver_payloads = [
        {
            "inferred": False,
            "equations": [],
            **{
                key: deepcopy(statement[key])
                for key in (
                    "index",
                    "type",
                    "author_label",
                    "system_number",
                    "statement",
                    "proof",
                    "references",
                )
            },
        }
        for statement in statements
    ]
    resolved = resolve_references(
        resolver_payloads,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    ).statements
    actual_edges = [
        [statement["index"], reference["resolved_index"]]
        for statement in resolved
        for reference in statement["references"]
        if "resolved_index" in reference
    ]

    assert actual_edges == golden["reference_edges"]
    assert resolved[0]["used_by"][0]["statement_index"] == 2


@pytest.mark.parametrize(
    "surface",
    [
        r"Lemma α. For every \(x \in \mathbb{R}\), \(x^2 \ge 0\).",
        "Proposition. The café and the cafe\u0301 OCR surfaces remain distinct.",
        "定理 3. 有限集合は可算である。",
        "OCR theorem: A  B   C preserves internal spacing exactly.",
    ],
)
def test_public_location_offsets_preserve_unicode_latex_and_ocr_surfaces(
    surface: str,
) -> None:
    prefix = "Reviewed prefix — do not absorb.\n\n"
    suffix = "\n\nReviewed suffix Ω."
    markdown = f"{prefix}{surface}{suffix}"

    [located] = locate_statement_rows_joint(
        [StatementLocationRequest(surface, _scope(markdown))],
        document_markdown=markdown,
    )

    expected = (len(prefix), len(prefix) + len(surface))
    assert located.location.document_span == expected
    assert markdown[slice(*expected)] == surface
    assert all(
        0 <= atom.span.start < atom.span.end <= len(markdown)
        for atom in located.statement_atoms
    )


def test_random_sparse_graph_keeps_forward_inverse_edges_coherent_and_detached() -> (
    None
):
    seed = 1779
    random_source = random.Random(seed)
    indices = list(range(0, 60, 3))
    expected_edges: set[tuple[int, int]] = set()
    statements: list[dict[str, object]] = []
    for source in indices:
        eligible = [target for target in indices if target != source]
        targets = sorted(random_source.sample(eligible, random_source.randint(0, 3)))
        expected_edges.update((source, target) for target in targets)
        statements.append(
            {
                "index": source,
                "type": "Theorem",
                "author_label": str(source + 1),
                "system_number": str(source + 1),
                "inferred": False,
                "statement": f"Sparse theorem {source}.",
                "proof": None,
                "equations": [],
                "references": [
                    {
                        "raw": f"Theorem {target + 1}",
                        "kind": "absolute",
                        "resolved_index": target,
                    }
                    for target in targets
                ],
            }
        )

    graph = ResolvedReferenceGraph.from_payloads(statements)
    first = graph.publish()
    forward = {
        (statement["index"], reference["resolved_index"])
        for statement in first
        for reference in statement["references"]
    }
    inverse = {
        (used_by["statement_index"], statement["index"])
        for statement in first
        for used_by in statement["used_by"]
    }

    assert forward == inverse == expected_edges, f"seed={seed}"
    first[0]["references"].clear()
    first[0]["used_by"].clear()
    second = graph.publish()
    assert {
        (statement["index"], reference["resolved_index"])
        for statement in second
        for reference in statement["references"]
    } == expected_edges, f"seed={seed}"
