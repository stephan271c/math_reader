"""Build the canonical target index for TeX reference resolution."""

from __future__ import annotations

from collections.abc import Mapping

from doc_processing.latex_utils.references.normalization import SourceLabelKey

from ..contracts import TexReferenceTarget, TexStatement
from ..reference_linking.target_index import (
    ReferenceTargetIndex,
    StatementReferenceFacts,
    build_statement_reference_target_index_from_facts,
    enrich_tex_reference_target_index,
)


def build_tex_reference_target_index(
    statements: tuple[TexStatement, ...],
    *,
    parser_targets: tuple[TexReferenceTarget, ...],
    non_math_label_scopes: Mapping[str, str],
    aux_label_to_number: Mapping[SourceLabelKey, str],
    statement_reference_facts: tuple[StatementReferenceFacts, ...],
) -> ReferenceTargetIndex:
    return enrich_tex_reference_target_index(
        build_statement_reference_target_index_from_facts(
            statements,
            statement_reference_facts,
            aux_label_to_number=aux_label_to_number,
        ),
        parser_targets=parser_targets,
        non_math_label_scopes=non_math_label_scopes,
    )


__all__ = ["build_tex_reference_target_index"]
