"""Explicit statement and TeX scenarios shared by reconciliation owner suites."""

from dataclasses import replace
from pathlib import Path

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.latex_utils.references.normalization import SourceLabelKey
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipResolution,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexSourceSpan,
    TexStatement,
    TexStatementDisplayProjection,
)
from doc_processing.tex_source.extraction import extract_tex_directory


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
    return TexStatement(
        tex_id=f"s{index}",
        canonical_type=statement_type,
        environment_name=statement_type,
        latex_label=f"thm:{index}",
        display_number=display_number,
        raw_tex=text,
        span=source_span(index, source_file=source_file),
        source_order=index * 2,
        document_position=TexDocumentPosition(index, 0),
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
