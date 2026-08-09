"""Typed statement/TeX scenarios shared by reconciliation boundary tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from doc_processing.tex_source.contracts import (
    TexCompilationArtifacts,
    TexDocumentPosition,
    TexExtractionResult,
    TexSourceSpan,
    TexStatement,
    TexStatementDisplayProjection,
)


def admitted_statement_payload(statement: str) -> dict[str, object]:
    """A complete admitted LLM payload with non-text fields worth preserving."""

    return {
        "type": "Theorem",
        "author_label": "Author 7",
        "system_number": "1",
        "inferred": True,
        "statement": statement,
        "proof": "The original proof remains attached.",
        "equations": ["x = y"],
        "references": [
            {
                "raw": "Lemma 2",
                "kind": "absolute",
                "citation": "L2",
                "target": "2",
            }
        ],
        "index": 0,
        "part_file": "part-7.json",
        "part_statement_index": 4,
    }


def unusable_tex_result(
    status: Literal["invalid", "unavailable"],
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status=status,
        selected_root=None,
        reachable_files=(),
        alternative_roots=(),
        source_tree_hash=None,
        statements=(),
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        compilation=TexCompilationArtifacts(),
    )


def available_tex_result(
    *,
    source_claim: str,
    display_number: str = "7",
) -> TexExtractionResult:
    span = TexSourceSpan("paper.tex", 0, len(source_claim), 1, 1)
    statement = TexStatement(
        tex_id="statement-1",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label="thm:1",
        display_number=display_number,
        raw_tex=source_claim,
        span=span,
        source_order=0,
        document_position=TexDocumentPosition(1, 0),
        environment_span=span,
        type_declaration_span=span,
        type_declaration_position=TexDocumentPosition(0, 0),
        type_declaration_origin="explicit",
        source_environment="theorem",
        display_type="theorem",
        type_mapping="exact",
        source_numbering="numbered",
    )
    return replace(
        TexExtractionResult(
            schema_version=1,
            status="available",
            selected_root="paper.tex",
            reachable_files=("paper.tex",),
            alternative_roots=(),
            source_tree_hash="fixture-hash",
            statements=(statement,),
            proof_candidates=(),
            reference_mentions=(),
            reference_targets=(),
            compilation=TexCompilationArtifacts(),
        ),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection(
                status="rendered",
                markdown=source_claim,
            )
        },
    )
