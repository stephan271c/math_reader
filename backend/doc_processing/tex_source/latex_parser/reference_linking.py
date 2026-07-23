"""Build the canonical target index for TeX reference resolution."""

from __future__ import annotations

from collections.abc import Mapping

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_reference_label_canonical,
    normalize_source_label_key,
)
from doc_processing.latex_utils.references.parsing import TAG_RE

from ..contracts import TexReferenceTarget, TexStatement
from ..latex_utils.syntax.environments import scan_latex_document
from ..latex_utils.syntax.math_spans import EQUATION_ENV_NAMES
from ..reference_linking.target_index import (
    ReferenceTargetIndex,
    build_statement_reference_target_index,
    enrich_tex_reference_target_index,
)


def _extract_statement_equation_numbers(
    scan_text: str,
    aux_label_to_number: Mapping[SourceLabelKey, str],
) -> list[str]:
    numbers: list[str] = []
    for raw_tag in TAG_RE.findall(scan_text):
        normalized = normalize_reference_label_canonical(raw_tag)
        if normalized and normalized not in numbers:
            numbers.append(normalized)
    for raw_label in LABEL_RE.findall(scan_text):
        normalized_label = normalize_source_label_key(raw_label)
        if not normalized_label:
            continue
        mapped = aux_label_to_number.get(normalized_label)
        if mapped and mapped not in numbers:
            numbers.append(mapped)
    return numbers


def _extract_statement_equation_labels(scan_text: str) -> list[str]:
    labels: list[str] = []
    for environment in scan_latex_document(scan_text, EQUATION_ENV_NAMES).environments:
        if environment.base_name not in EQUATION_ENV_NAMES:
            continue
        for raw_label in LABEL_RE.findall(environment.body(scan_text)):
            normalized = normalize_source_label_key(raw_label)
            if normalized and normalized not in labels:
                labels.append(normalized)
    return labels


def _statement_equation_facts(
    scan_text: str,
    aux_label_to_number: Mapping[SourceLabelKey, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(_extract_statement_equation_labels(scan_text)),
        tuple(_extract_statement_equation_numbers(scan_text, aux_label_to_number)),
    )


def build_tex_reference_target_index(
    statements: tuple[TexStatement, ...],
    *,
    parser_targets: tuple[TexReferenceTarget, ...],
    non_math_label_scopes: Mapping[str, str],
    aux_label_to_number: Mapping[SourceLabelKey, str],
    statement_label_aliases: Mapping[int, tuple[str, ...]],
    statement_scan_texts: Mapping[int, str],
) -> ReferenceTargetIndex:
    return enrich_tex_reference_target_index(
        build_statement_reference_target_index(
            statements,
            aux_label_to_number=aux_label_to_number,
            equation_fact_provider=_statement_equation_facts,
            statement_label_aliases=statement_label_aliases,
            statement_scan_texts=statement_scan_texts,
        ),
        parser_targets=parser_targets,
        non_math_label_scopes=non_math_label_scopes,
    )


__all__ = ["build_tex_reference_target_index"]
