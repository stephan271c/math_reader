"""Historical, read-only corpus diagnostics for reconciliation experiments.

The command adapts historical TeX and resolved-LLM artifacts into production
contracts. It never rewrites corpus inputs and keeps automatic recovery disabled;
its loose review format is not a release or production rollout gate.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from core.digests import canonical_json_sha256, sha256_hex
from doc_processing.extraction.parts import (
    FlattenedStatement,
    admit_flattened_statements,
)
from doc_processing.extraction.normalization import (
    EXTRACTION_STATEMENT_TYPES,
    REFERENCE_KINDS,
)
from doc_processing.reconciliation import ReconciliationPolicy, reconcile_statements
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    AuxCompilationSummary,
    ProofOwnershipResolution,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


EVALUATION_SCHEMA_VERSION = 1
EVALUATION_POLICY_VERSION = "reconciliation-corpus-gate-v1"
MIN_REVIEWED_PRECISION = 0.99


@dataclass(frozen=True, slots=True)
class HistoricalTexExtraction:
    """Reconstructed canonical targets plus the mapping-free legacy AUX posture.

    Reconciliation consumes ``result``. Re-serialization and audits consume
    ``aux_summary``; the historical artifact does not contain the mappings
    required to construct an available live :class:`AuxCompilationResult`.
    """

    result: TexExtractionResult
    aux_summary: AuxCompilationSummary


@dataclass(frozen=True, slots=True)
class _HistoricalLlmStatements:
    statements: tuple[FlattenedStatement, ...]
    statement_spans: Mapping[int, TextSpan | None]


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _strict_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _source_span(row: Mapping[str, Any], index: int) -> TexSourceSpan:
    line = _strict_int(row.get("line_number")) or index + 1
    return TexSourceSpan(
        source_file=str(
            row.get("source_file_rel") or row.get("source_file") or "unknown.tex"
        ),
        char_start=index * 2,
        char_end=index * 2 + 1,
        line_start=line,
        line_end=line,
    )


def _historical_aux_summary(payload: Mapping[str, Any]) -> AuxCompilationSummary:
    aux_compile = payload.get("aux_compile")
    if not isinstance(aux_compile, Mapping):
        return AuxCompilationSummary()
    raw_attempts = aux_compile.get("attempts")
    attempts = (
        raw_attempts
        if isinstance(raw_attempts, int)
        and not isinstance(raw_attempts, bool)
        and raw_attempts >= 0
        else 0
    )
    available = aux_compile.get("available") is True and attempts > 0
    raw_engine = aux_compile.get("engine")
    engine = (
        raw_engine
        if available and isinstance(raw_engine, str) and bool(raw_engine.strip())
        else None
    )
    return AuxCompilationSummary(
        available=available,
        engine=engine,
        attempts=attempts,
        had_errors=aux_compile.get("had_errors") is True,
    )


def _legacy_tex_result(payload: Mapping[str, Any]) -> HistoricalTexExtraction:
    rows = payload.get("statements")
    if not isinstance(rows, list):
        raise ValueError("historical TeX artifact requires a statements array")
    statements: list[TexStatement] = []
    proofs: list[TexProofCandidate] = []
    mentions: list[TexReferenceMention] = []
    targets: dict[int, TexReferenceTarget] = {}

    for index, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping):
            raise ValueError("historical TeX statement row must be an object")
        tex_id = f"tex-statement-{index}"
        proof_text = raw_row.get("proof")
        if isinstance(proof_text, str) and proof_text.strip():
            proof_id = f"tex-proof-{index}"
            proofs.append(
                TexProofCandidate(
                    proof_id=proof_id,
                    raw_tex=proof_text,
                    span=_source_span(raw_row, index),
                    source_order=index,
                    title=None,
                    ownership=ProofOwnershipResolution(
                        status="resolved",
                        claim_kind="structural",
                        owner_statement_id=tex_id,
                        method="structural",
                    ),
                )
            )

        mention_ids: list[str] = []
        raw_references = raw_row.get("references")
        if isinstance(raw_references, list):
            for reference_index, raw_reference in enumerate(raw_references):
                if not isinstance(raw_reference, Mapping):
                    continue
                mention_id = f"tex-reference-{index}-{reference_index}"
                mention_ids.append(mention_id)
                target_index = _strict_int(raw_reference.get("target_index"))
                target_collection = raw_reference.get("target_collection")
                target_ids: tuple[str, ...] = ()
                status = "unlinked"
                if target_collection == "statements" and target_index is not None:
                    target = targets.setdefault(
                        target_index,
                        TexReferenceTarget(
                            target_id=f"tex-target-{target_index}",
                            target_kind="statement",
                            display_number=(
                                str(raw_reference.get("target"))
                                if raw_reference.get("target") is not None
                                else None
                            ),
                            statement_id=f"tex-statement-{target_index}",
                        ),
                    )
                    target_ids = (target.target_id,)
                    status = "linked"
                mentions.append(
                    TexReferenceMention(
                        mention_id=mention_id,
                        owner_kind="statement",
                        owner_id=tex_id,
                        raw_tex=str(raw_reference.get("raw") or ""),
                        command="ref",
                        labels=(),
                        span=_source_span(raw_row, index),
                        resolution_status=cast(Any, status),
                        target_ids=target_ids,
                    )
                )

        statements.append(
            TexStatement(
                tex_id=tex_id,
                canonical_type=str(raw_row.get("type") or "theorem").casefold(),
                environment_name=str(raw_row.get("type") or "theorem").casefold(),
                latex_label=(
                    str(raw_row.get("label")) if raw_row.get("label") else None
                ),
                display_number=(
                    str(raw_row.get("display_number"))
                    if raw_row.get("display_number")
                    else None
                ),
                raw_tex=str(raw_row.get("statement") or ""),
                span=_source_span(raw_row, index),
                source_order=index,
            )
        )

    source_files = payload.get("source_files_rel") or payload.get("source_files") or []
    source_files = [str(item) for item in source_files if isinstance(item, str)]
    if not source_files:
        raise ValueError("historical TeX artifact requires a non-empty source graph")
    return HistoricalTexExtraction(
        result=TexExtractionResult(
            schema_version=1,
            status="available",
            selected_root=source_files[0],
            reachable_files=tuple(source_files),
            # Historical artifacts record the source graph, not rejected roots.
            alternative_roots=(),
            source_tree_hash=canonical_json_sha256(payload),
            statements=tuple(statements),
            proof_candidates=tuple(proofs),
            reference_mentions=tuple(mentions),
            reference_targets=tuple(targets[index] for index in sorted(targets)),
            # The artifact carries no live mapping dictionaries. Its historical
            # compiler posture remains adjacent in ``aux_summary`` below.
            aux=AuxCompilationResult(),
        ),
        aux_summary=_historical_aux_summary(payload),
    )


def _historical_reference(
    value: object,
    *,
    artifact: Path,
    statement_index: int,
    reference_index: int,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"{artifact} statement {statement_index} reference {reference_index} "
            "must be an object"
        )
    raw = value.get("raw")
    kind = value.get("kind")
    citation = value.get("citation")
    target = value.get("target")
    if not isinstance(raw, str):
        raise ValueError(
            f"{artifact} statement {statement_index} reference {reference_index} "
            "field 'raw' must be a string"
        )
    if not isinstance(kind, str) or kind not in REFERENCE_KINDS:
        raise ValueError(
            f"{artifact} statement {statement_index} reference {reference_index} "
            "field 'kind' is invalid"
        )
    if citation is not None and not isinstance(citation, str):
        raise ValueError(
            f"{artifact} statement {statement_index} reference {reference_index} "
            "field 'citation' must be string|null"
        )
    if target is not None and not isinstance(target, str):
        raise ValueError(
            f"{artifact} statement {statement_index} reference {reference_index} "
            "field 'target' must be string|null"
        )
    return {"raw": raw, "kind": kind, "citation": citation, "target": target}


def _llm_statements(
    payload: Mapping[str, Any], *, artifact: Path, markdown: str
) -> _HistoricalLlmStatements:
    """Adapt legacy resolved-statement JSON at its historical file boundary."""

    rows = payload.get("statements")
    if not isinstance(rows, list):
        raise ValueError(f"{artifact} requires a statements array")
    adapted: list[dict[str, Any]] = []
    raw_spans: list[tuple[bool, object, bool, object]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{artifact} statement {index} must be an object")
        raw_type = row.get("type")
        if not isinstance(raw_type, str):
            raise ValueError(
                f"{artifact} statement {index} field 'type' must be a string"
            )
        statement_type = raw_type.title()
        if statement_type not in EXTRACTION_STATEMENT_TYPES:
            raise ValueError(
                f"{artifact} statement {index} field 'type' is not canonicalizable"
            )
        equations = row.get("equations", [])
        if not isinstance(equations, list) or not all(
            isinstance(equation, str) for equation in equations
        ):
            raise ValueError(
                f"{artifact} statement {index} field 'equations' must be a string list"
            )
        references = row.get("references", [])
        if not isinstance(references, list):
            raise ValueError(
                f"{artifact} statement {index} field 'references' must be a list"
            )
        raw_spans.append(
            (
                "markdown_start_offset" in row,
                row.get("markdown_start_offset"),
                "markdown_end_offset" in row,
                row.get("markdown_end_offset"),
            )
        )
        adapted.append(
            {
                "type": statement_type,
                "author_label": row.get("author_label"),
                "system_number": row.get("system_number"),
                "inferred": row.get("inferred", False),
                "statement": row.get("statement"),
                "proof": row.get("proof"),
                "equations": equations,
                "references": [
                    _historical_reference(
                        reference,
                        artifact=artifact,
                        statement_index=index,
                        reference_index=reference_index,
                    )
                    for reference_index, reference in enumerate(references)
                ],
                "index": row.get("index"),
                "part_file": row.get("part_file"),
                "part_statement_index": row.get("part_statement_index"),
            }
        )
    try:
        statements = admit_flattened_statements(adapted)
    except ValueError as exc:
        raise ValueError(
            f"{artifact} violates the flattened statement contract: {exc}"
        ) from exc

    spans = {
        index: _historical_statement_span(
            raw_start,
            raw_end,
            start_present=start_present,
            end_present=end_present,
            statement=statements[index],
            markdown=markdown,
            artifact=artifact,
            statement_index=index,
        )
        for index, (start_present, raw_start, end_present, raw_end) in enumerate(
            raw_spans
        )
    }
    return _HistoricalLlmStatements(
        statements=statements,
        statement_spans=MappingProxyType(spans),
    )


def _historical_statement_span(
    raw_start: object,
    raw_end: object,
    *,
    start_present: bool,
    end_present: bool,
    statement: FlattenedStatement,
    markdown: str,
    artifact: Path,
    statement_index: int,
) -> TextSpan | None:
    start_field = "markdown_start_offset"
    end_field = "markdown_end_offset"
    if start_present != end_present:
        raise ValueError(
            f"{artifact} statement {statement_index} fields {start_field!r} and "
            f"{end_field!r} must be provided together"
        )
    if not start_present:
        return None
    if raw_start is None and raw_end is None:
        return None
    for field_name, value in ((start_field, raw_start), (end_field, raw_end)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(
                f"{artifact} statement {statement_index} field {field_name!r} "
                "must be a non-boolean integer"
            )
    span = TextSpan.try_from_offsets(raw_start, raw_end, text_length=len(markdown))
    if span is None:
        raise ValueError(
            f"{artifact} statement {statement_index} fields {start_field!r} and "
            f"{end_field!r} do not form a non-empty in-bounds span"
        )
    if markdown[span.start : span.end] != statement.statement:
        raise ValueError(
            f"{artifact} statement {statement_index} fields {start_field!r} and "
            f"{end_field!r} do not select the admitted statement text"
        )
    return span


def _llm_spans(
    adapted: _HistoricalLlmStatements, markdown: str
) -> dict[int, tuple[int, int] | None]:
    spans: dict[int, tuple[int, int] | None] = {}
    cursor = 0
    for index, statement in enumerate(adapted.statements):
        explicit = adapted.statement_spans[index]
        if explicit is not None:
            spans[index] = (explicit.start, explicit.end)
            cursor = explicit.end
            continue
        text = statement.statement
        if not text:
            spans[index] = None
            continue
        located = markdown.find(text, cursor)
        if located < 0:
            located = markdown.find(text)
        spans[index] = (located, located + len(text)) if located >= 0 else None
        if located >= 0:
            cursor = located + len(text)
    return spans


def _paper_id(resolved_path: Path) -> str:
    for parent in resolved_path.parents:
        if (parent / f"{parent.name}.md").is_file():
            return parent.name
    return resolved_path.parents[3].name


def _unique_path(paths: Sequence[Path], *, description: str) -> Path:
    if not paths:
        raise FileNotFoundError(f"missing {description}")
    return sorted(paths, key=lambda path: (len(path.parts), path.as_posix()))[0]


def _evaluate_paper(
    *,
    paper_id: str,
    tex_path: Path,
    markdown_path: Path,
    resolved_path: Path,
    verifier_path: Path | None,
    policy: ReconciliationPolicy,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tex_payload = _load_object(tex_path)
    llm_payload = _load_object(resolved_path)
    markdown = markdown_path.read_text(encoding="utf-8")
    historical = _legacy_tex_result(tex_payload)
    tex_result = historical.result
    aux_summary = historical.aux_summary
    llm = _llm_statements(llm_payload, artifact=resolved_path, markdown=markdown)
    reconciliation = reconcile_statements(
        llm.statements,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans=_llm_spans(llm, markdown),
        policy=policy,
    )
    projection_error: str | None = None
    projection = None
    try:
        projection = project_reconciled_tex_statement_reference_edges(
            reconciliation.statements,
            tex_result=tex_result,
            reconciliation=reconciliation,
        )
    except ValueError as exc:
        projection_error = type(exc).__name__

    proof_rows = list(reconciliation.proof_decisions)
    repair_by_pair = {
        (decision.tex_id, decision.llm_stable_id): decision
        for decision in reconciliation.body_repair_decisions
    }
    location_by_final_index = dict(reconciliation.statement_locations)
    final_index_by_tex = dict(reconciliation.tex_to_final_index)

    def classification(tex_index: int) -> str:
        link = reconciliation.link_decisions[tex_index]
        if link.outcome == "unlinked":
            return "unmatched"
        assert link.llm_stable_id is not None
        repair = repair_by_pair[(link.tex_id, link.llm_stable_id)]
        return "recovered" if repair.action != "keep" else "matched"

    classifications = Counter(
        classification(tex_index)
        for tex_index in range(len(reconciliation.link_decisions))
    )
    for classification_name in ("matched", "recovered", "unmatched"):
        classifications[classification_name] += 0
    reason_counts = Counter(
        reason
        for reason in (
            *(decision.reason for decision in reconciliation.link_decisions),
            *(decision.reason for decision in reconciliation.body_repair_decisions),
        )
        if reason is not None
    )
    statement_offsets: dict[str, tuple[int | None, int | None]] = {}
    for tex_index, link in enumerate(reconciliation.link_decisions):
        final_index = final_index_by_tex.get(tex_index)
        location = (
            location_by_final_index.get(final_index)
            if final_index is not None
            else None
        )
        statement_offsets[link.tex_id] = (
            location.location.document_span if location is not None else (None, None)
        )
    proof_distances = [
        proof.markdown_start_offset - owner_end
        for proof in proof_rows
        if proof.owner_tex_id is not None
        and proof.markdown_start_offset is not None
        and (owner_offsets := statement_offsets.get(proof.owner_tex_id)) is not None
        and (owner_end := owner_offsets[1]) is not None
    ]
    exact_span_count = sum(
        bool(
            markdown[
                location.location.document_span[0] : location.location.document_span[1]
            ]
        )
        for location in location_by_final_index.values()
    )
    verifier = _load_object(verifier_path) if verifier_path is not None else None
    report = {
        "paper_id": paper_id,
        "selected_root": tex_result.selected_root,
        "reachable_files": list(tex_result.reachable_files),
        "excluded_tex_files": list(tex_result.alternative_roots),
        "tex_statement_count": len(tex_result.statements),
        "llm_statement_count": len(llm.statements),
        "final_statement_count": len(reconciliation.statements),
        "llm_matched_count": classifications["matched"],
        "classifications": dict(sorted(classifications.items())),
        "ambiguous_count": classifications["ambiguous"],
        "unmatched_count": classifications["unmatched"],
        "type_conflict_count": 0,
        "accepted_recovered_count": sum(
            decision.action == "replace_from_ocr"
            for decision in reconciliation.body_repair_decisions
        ),
        "truncation_or_completeness_rejections": sum(
            count
            for reason, count in reason_counts.items()
            if "completeness" in reason or "truncat" in reason
        ),
        "ocr_span_valid_count": exact_span_count,
        "overlap_conflict_count": sum(
            count for reason, count in reason_counts.items() if "overlap" in reason
        ),
        "proofs": {
            "owned": sum(proof.owner_tex_id is not None for proof in proof_rows),
            "attached": sum(proof.decision == "attached" for proof in proof_rows),
            "ambiguous": sum(proof.decision == "ambiguous" for proof in proof_rows),
            "unowned": sum(proof.owner_tex_id is None for proof in proof_rows),
            "before_owner": sum(
                proof.decision == "before_owner" for proof in proof_rows
            ),
            "location_methods": dict(
                sorted(
                    Counter(
                        proof.location_method or "none" for proof in proof_rows
                    ).items()
                )
            ),
            "distance_chars": {
                "count": len(proof_distances),
                "minimum": min(proof_distances) if proof_distances else None,
                "maximum": max(proof_distances) if proof_distances else None,
            },
        },
        "reference_projection": (
            asdict(projection.totals) if projection is not None else None
        ),
        "reference_projection_error_type": projection_error,
        "reference_decisions": (
            dict(sorted(Counter(row.decision for row in projection.decisions).items()))
            if projection is not None
            else None
        ),
        "aux_status": aux_summary.historical_status,
        "matcher_policy": asdict(policy),
        "input_hashes": {
            "tex": sha256_hex(tex_path.read_bytes()),
            "markdown": sha256_hex(markdown),
            "llm": sha256_hex(resolved_path.read_bytes()),
            "verifier": (
                sha256_hex(verifier_path.read_bytes())
                if verifier_path is not None
                else None
            ),
        },
        "verifier_summary": (
            verifier.get("summary") if isinstance(verifier, Mapping) else None
        ),
    }

    llm_index_by_stable_id = {
        f"{row.part_file}#{row.part_statement_index}": index
        for index, row in enumerate(llm.statements)
    }
    review: list[dict[str, Any]] = []
    for tex_index, decision in enumerate(reconciliation.link_decisions):
        tex_statement = tex_result.statements[tex_index]
        decision_classification = classification(tex_index)
        repair = (
            repair_by_pair[(decision.tex_id, decision.llm_stable_id)]
            if decision.outcome == "linked" and decision.llm_stable_id is not None
            else None
        )
        categories: list[str] = []
        if decision_classification == "recovered":
            categories.append("recovery")
        if decision.outcome == "linked" and decision.exact_safe is False:
            categories.append("fuzzy_threshold")
        llm_index = (
            llm_index_by_stable_id.get(decision.llm_stable_id)
            if decision.llm_stable_id is not None
            else None
        )
        if llm_index is not None and llm_index != tex_index:
            categories.append("reordered")
        if len(tex_statement.raw_tex) >= 500 or any(
            marker in tex_statement.raw_tex
            for marker in (r"\begin{enumerate}", r"\begin{equation}", r"\[")
        ):
            categories.append("long_or_structured")
        if repair is not None and (
            "truncat" in repair.reason or "completeness" in repair.reason
        ):
            categories.append("truncated_or_repeated_candidate")
        if tex_index == 0 and decision_classification == "matched":
            categories.extend(
                ("exact_match_baseline", f"aux_{aux_summary.historical_status}")
            )
        if not categories:
            continue
        review.append(
            {
                "kind": "statement",
                "paper_id": paper_id,
                "tex_index": tex_index,
                "tex_id": decision.tex_id,
                "classification": decision_classification,
                "matching_method": ("exact" if decision.exact_safe else "fuzzy")
                if decision.outcome == "linked"
                else None,
                "type_conflict": False,
                "best_score": (
                    decision.scores.ordered_similarity
                    if decision.scores is not None
                    else None
                ),
                "runner_up_score": None,
                "categories": sorted(set(categories)),
                "ocr_offsets": list(statement_offsets[decision.tex_id]),
                "tex_excerpt": tex_statement.raw_tex[:500],
                "review": {
                    "correct": None,
                    "template_contamination": None,
                    "truncated_or_wrong_span": None,
                },
            }
        )
    return report, review


def evaluate_corpus(
    *,
    data_root: Path,
    processed_data_root: Path,
    processed_output_root: Path,
    model: str = "GLM-5",
    paper_ids: Sequence[str] = (),
    limit: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = ReconciliationPolicy(automatic_recovery_enabled=False)
    resolved_paths = sorted(
        processed_output_root.glob(f"**/llm_output/{model}/resolved_statements.json")
    )
    requested_papers = frozenset(paper_ids)
    if requested_papers:
        resolved_paths = [
            path for path in resolved_paths if _paper_id(path) in requested_papers
        ]
    if limit is not None:
        resolved_paths = resolved_paths[:limit]
    paper_reports: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for resolved_path in resolved_paths:
        paper_id = _paper_id(resolved_path)
        try:
            tex_path = _unique_path(
                list(data_root.glob(f"**/{paper_id}/statements.json")),
                description=f"TeX artifact for {paper_id}",
            )
            markdown_path = _unique_path(
                list(processed_data_root.glob(f"**/{paper_id}.md")),
                description=f"OCR Markdown for {paper_id}",
            )
            verifier_candidates = list(
                processed_output_root.glob(
                    f"**/{paper_id}/**/llm_output/{model}/verification_report.json"
                )
            )
            verifier_path = (
                _unique_path(verifier_candidates, description="verifier report")
                if verifier_candidates
                else None
            )
            paper_report, paper_review = _evaluate_paper(
                paper_id=paper_id,
                tex_path=tex_path,
                markdown_path=markdown_path,
                resolved_path=resolved_path,
                verifier_path=verifier_path,
                policy=policy,
            )
        except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
            skipped.append({"paper_id": paper_id, "reason_type": type(exc).__name__})
            continue
        paper_reports.append(paper_report)
        review_rows.extend(paper_review)

    report = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "policy_version": EVALUATION_POLICY_VERSION,
        "automatic_recovery_enabled": False,
        "paper_count": len(paper_reports),
        "skipped": skipped,
        "papers": paper_reports,
    }
    review = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "policy_version": EVALUATION_POLICY_VERSION,
        "minimum_precision": MIN_REVIEWED_PRECISION,
        "rows": review_rows,
    }
    return report, review


def reviewed_recovery_gate(review_payload: Mapping[str, Any]) -> dict[str, Any]:
    rows = review_payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("review payload requires rows")
    proposed = [
        row
        for row in rows
        if isinstance(row, Mapping)
        and isinstance(row.get("categories"), list)
        and "recovery" in row["categories"]
        and isinstance(row.get("review"), Mapping)
    ]
    reviewed = [row for row in proposed if row["review"].get("correct") is not None]
    correct = sum(row["review"].get("correct") is True for row in reviewed)
    precision = correct / len(reviewed) if reviewed else 0.0
    contamination = sum(
        row["review"].get("template_contamination") is True for row in reviewed
    )
    bad_spans = sum(
        row["review"].get("truncated_or_wrong_span") is True for row in reviewed
    )
    passed = (
        bool(proposed)
        and len(reviewed) == len(proposed)
        and precision >= MIN_REVIEWED_PRECISION
        and contamination == 0
        and bad_spans == 0
    )
    return {
        "passed": passed,
        "proposed_count": len(proposed),
        "reviewed_count": len(reviewed),
        "correct_count": correct,
        "precision": precision,
        "template_contamination_count": contamination,
        "truncated_or_wrong_span_count": bad_spans,
        "minimum_precision": MIN_REVIEWED_PRECISION,
    }


def _assert_output_outside_inputs(output: Path, roots: Sequence[Path]) -> None:
    resolved = output.resolve()
    if any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError("evaluation outputs must be outside corpus input roots")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--processed-data-root", type=Path, required=True)
    parser.add_argument("--processed-output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-output", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument(
        "--paper-id",
        action="append",
        default=[],
        help="evaluate only this paper id; repeat for a fixed sample",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    roots = [args.data_root, args.processed_data_root, args.processed_output_root]
    _assert_output_outside_inputs(args.output, roots)
    _assert_output_outside_inputs(args.review_output, roots)
    report, review = evaluate_corpus(
        data_root=args.data_root,
        processed_data_root=args.processed_data_root,
        processed_output_root=args.processed_output_root,
        model=args.model,
        paper_ids=args.paper_id,
        limit=args.limit,
    )
    if args.labels is not None:
        labeled_review = _load_object(args.labels)
        report["reviewed_recovery_gate"] = reviewed_recovery_gate(labeled_review)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.review_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.review_output.write_text(
        json.dumps(review, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
