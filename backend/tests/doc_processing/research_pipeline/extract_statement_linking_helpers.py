from pathlib import Path

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.equation_candidates import (
    extract_equation_candidates,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.label_index import (
    build_global_label_index,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.reference_linking import (
    link_references,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.statement_extraction import (
    parse_statements,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)


def _blocked_spans(statements: list[dict]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for stmt in statements:
        span = stmt.get("_statement_span")
        if isinstance(span, tuple):
            spans.append((int(span[0]), int(span[1])))
        proof_span = stmt.get("_proof_span")
        if isinstance(proof_span, tuple):
            spans.append((int(proof_span[0]), int(proof_span[1])))
    return spans


def _link(
    tex: str,
    *,
    aux_compile_available: bool = True,
    aux_label_to_number: dict[str, str] | None = None,
    aux_bib_key_to_marker: dict[str, str] | None = None,
    bibliography_registry: dict[str, dict[str, str]] | None = None,
    reference_policy: ReferencePolicy | None = None,
    non_math_label_scopes: dict[str, str] | None = None,
    non_math_label_objects: dict[str, list[dict]] | None = None,
) -> tuple[list[dict], list[dict]]:
    path = Path("paper.tex")
    normalized = normalize_latex_structure_aliases(tex)
    statements = parse_statements(tex, path, normalized_content=normalized)
    for idx, stmt in enumerate(statements):
        stmt["index"] = idx
    effective_aux_label_to_number = aux_label_to_number or {}
    equation_candidates = extract_equation_candidates(
        normalized,
        source_file=path.name,
        source_file_rel=path.name,
        blocked_spans=_blocked_spans(statements),
        aux_label_to_number=effective_aux_label_to_number,
    )
    global_label_index = build_global_label_index({path.name: normalized})
    ref_objects = link_references(
        statements,
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry
        or {
            "smith24": {
                "bib_key": "smith24",
                "citation_marker": "12",
                "entry_text": "Smith, 2024.",
                "source_file": "paper.tex",
            }
        },
        non_math_label_scopes=non_math_label_scopes or {},
        non_math_label_objects=non_math_label_objects or {},
        aux_label_to_number=effective_aux_label_to_number,
        aux_bib_key_to_marker=aux_bib_key_to_marker or {"smith24": "12"},
        aux_compile_available=aux_compile_available,
        reference_policy=reference_policy or ReferencePolicy(),
        global_label_index=global_label_index,
    )
    return statements, ref_objects
