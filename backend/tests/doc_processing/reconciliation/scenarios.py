"""Explicit statement and TeX scenarios shared by reconciliation owner suites."""

from dataclasses import replace
from pathlib import Path
from collections.abc import Sequence

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    extraction_part_source_scope,
)
from doc_processing.extraction.region_enrichment import _pre_reconciliation_locations
from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_label_canonical,
)
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipResolution,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
    TexStatementNumberAuthority,
    TexStatementDisplayProjection,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from doc_processing.reconciliation.contracts import (
    ReconciliationPolicy,
    ReconciliationResult,
)
from doc_processing.reconciliation.reconciler import _reconcile_admitted_statements


def llm_statement(
    text: str,
    index: int,
    *,
    statement_type: str = "Theorem",
    author_label: str | None = None,
    proof: str | None = None,
    equations: list[str] | None = None,
    references: list[dict[str, object]] | None = None,
) -> FlattenedStatement:
    return FlattenedStatement.from_payload(
        {
            "type": statement_type,
            "author_label": author_label,
            "system_number": str(index + 1),
            "inferred": False,
            "statement": text,
            "proof": proof,
            "equations": equations or [],
            "references": references or [],
            "index": index,
            "part_file": "part.json",
            "part_statement_index": index,
        }
    )


def reconcile_with_part_scope(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult,
    policy: ReconciliationPolicy | None = None,
    part_start: int = 0,
    part_end: int | None = None,
) -> ReconciliationResult:
    """Reconcile with the prepared originating-part evidence used in production."""

    rows = list(statements)
    resolved_part_end = len(markdown_text) if part_end is None else part_end
    part = extraction_part_source_scope(
        part_name="part.json",
        source_chunk_id="part",
        raw_text=markdown_text[part_start:resolved_part_end],
        document_start=part_start,
        document_end=resolved_part_end,
        document_markdown=markdown_text,
    )
    carried = _pre_reconciliation_locations(
        rows,
        statement_source_scopes={row.index: part for row in rows},
        document_markdown=markdown_text,
        search_context=PreparedStatementSearchContext(),
    )
    return _reconcile_admitted_statements(
        rows,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations={
            index: result.canonical_location for index, result in carried.items()
        },
        llm_location_results=carried,
        policy=policy,
    )


def source_span(index: int, *, source_file: str = "paper.tex") -> TexSourceSpan:
    return TexSourceSpan(
        source_file,
        index * 100,
        index * 100 + 50,
        index + 1,
        index + 2,
    )


def tex_statement(
    index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    display_number: str | None = None,
    source_file: str = "paper.tex",
) -> TexStatement:
    span = source_span(index, source_file=source_file)
    label = SourceLabelKey(f"thm:{index}")
    canonical_display = normalize_label_canonical(display_number)
    canonical_display = (
        canonical_display
        if canonical_display is not None
        and "{" not in canonical_display
        and "}" not in canonical_display
        else None
    )
    return TexStatement(
        tex_id=f"s{index}",
        canonical_type=statement_type,
        environment_name=statement_type,
        latex_label=label,
        display_number=display_number,
        raw_tex=text,
        span=span,
        source_order=index * 2,
        document_position=TexDocumentPosition(index, 0),
        number_authority=(
            TexStatementNumberAuthority(
                authoritative=canonical_display is not None,
                reason=(
                    "authoritative"
                    if canonical_display is not None
                    else "noncanonical_number"
                ),
                label_role="primary",
                source_label=label,
                source_span=span,
                display_number=display_number,
                canonical_display_number=canonical_display,
                active_definition_count=1,
                mapping_origin="fresh_success",
                aux_file="paper.aux",
                compile_target="paper.tex",
                engine="fixture",
                attempt_ordinal=1,
                selected_root="paper.tex",
            )
            if display_number is not None
            else TexStatementNumberAuthority(
                authoritative=False,
                reason="unlabeled",
                label_role="none",
            )
        ),
    )


def tex_proof(
    index: int,
    text: str,
    *,
    owner_id: str | None,
    title: str | None = None,
    status: str = "associated",
) -> TexProofCandidate:
    ownership = (
        ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id=owner_id,
            method="structural",
        )
        if status == "associated" and owner_id is not None
        else ProofOwnershipResolution(status="none", claim_kind="none")
    )
    return TexProofCandidate(
        proof_id=f"p{index}",
        raw_tex=text,
        span=source_span(index + 20),
        source_order=index * 2 + 1,
        title=title,
        document_position=TexDocumentPosition(index, 50),
        ownership=ownership,
    )


def tex_result(
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...] = (),
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="hash",
        statements=statements,
        proof_candidates=proofs,
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(),
    )


def tex_result_with_statement_reference(
    source: TexStatement,
    target: TexStatement,
) -> TexExtractionResult:
    target_label = target.latex_label
    if not target_label:
        raise ValueError("statement reference target requires a LaTeX label")

    reference_target = TexReferenceTarget(
        target_id="target-recovery",
        target_kind="statement",
        latex_label=target_label,
        display_number=target.display_number,
        statement_id=target.tex_id,
    )
    mention = TexReferenceMention(
        mention_id="mention-recovery",
        owner_kind="statement",
        owner_id=source.tex_id,
        raw_tex=rf"\ref{{{target_label}}}",
        command="ref",
        labels=(target_label,),
        span=source_span(40),
        resolution_status="linked",
        target_ids=(reference_target.target_id,),
    )
    return replace(
        tex_result((source, target)),
        reference_mentions=(mention,),
        reference_targets=(reference_target,),
    )


def tex_with_display(
    statement: TexStatement,
    display_text: str,
) -> TexExtractionResult:
    return replace(
        tex_result((statement,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection(
                status="rendered",
                markdown=display_text,
            )
        },
    )


def extract_with_aux(
    source_root: Path,
    labels: dict[SourceLabelKey, str],
) -> TexExtractionResult:
    def compile_aux(_source_root: Path) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number=labels,
        )

    return extract_tex_directory(source_root, aux_compiler=compile_aux)
