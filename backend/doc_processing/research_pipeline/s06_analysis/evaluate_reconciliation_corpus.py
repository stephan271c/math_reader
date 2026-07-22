"""Build a cryptographically bound review manifest for production reconciliation.

Corpus discovery and historical-artifact adaptation live here.  Statement,
proof, source selection, and reference decisions are delegated to ordinary
``doc_processing`` implementations used by the application.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
from typing import Any, cast

from core.digests import canonical_json_sha256, sha256_hex
from doc_processing.evidence_identity import (
    EVIDENCE_IDENTITY_SCHEMA_VERSION,
    build_decision_identity,
    build_review_row_identity,
    build_source_identity,
)
from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.extraction.statement_spans import locate_statement_span
from doc_processing.reconciliation import (
    RECONCILIATION_SCHEMA_VERSION,
    ReconciliationPolicy,
    ReconciliationResult,
    reconcile_statements,
)
from doc_processing.references.resolver import resolve_references
from doc_processing.references.tex_overlay import (
    TEX_REFERENCE_PROJECTION_POLICY_VERSION,
    TEX_REFERENCE_PROJECTION_SCHEMA_VERSION,
    TexReferenceProjectionResult,
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.tex_source import TEX_EXTRACTION_SCHEMA_VERSION, extract_tex_source
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    TexExtractionResult,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)

from .reconciliation_evidence_contracts import (
    EVALUATION_SCHEMA_VERSION,
    LABEL_SCHEMA_VERSION,
    REQUIRED_REVIEW_FIELDS,
    InputArtifact,
    ReviewEvidenceRow,
    SourceGraphEvidence,
    finalize_manifest,
    validate_bound_labels,
)


EVALUATION_POLICY_VERSION = "reconciliation-corpus-gate-v2"
MIN_REVIEWED_PRECISION = 0.99
FUZZY_THRESHOLD_REVIEW_BAND = 0.02
REFERENCE_RESOLUTION_PROFILE = {
    "link_equation_bboxes": False,
    "bbox_near_window": 40,
    "bbox_global_fallback": False,
    "bbox_anchor_topk": 3,
}


def _version_manifest(policy: ReconciliationPolicy) -> dict[str, object]:
    reconciliation_policy = asdict(policy)
    reconciliation_policy["edge_ngram_sizes"] = list(policy.edge_ngram_sizes)
    return {
        "identity_schema_version": EVIDENCE_IDENTITY_SCHEMA_VERSION,
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "evaluation_policy_version": EVALUATION_POLICY_VERSION,
        "reconciliation_schema_version": RECONCILIATION_SCHEMA_VERSION,
        "reconciliation_policy": reconciliation_policy,
        "reconciliation_policy_hash": canonical_json_sha256(reconciliation_policy),
        "tex_extraction_schema_version": TEX_EXTRACTION_SCHEMA_VERSION,
        "aux_evaluation_profile": {
            "state": "not_evaluated",
            "aux_parser_version": None,
            "runner_policy_version": None,
        },
        "reference_projection": {
            "schema_version": TEX_REFERENCE_PROJECTION_SCHEMA_VERSION,
            "policy_version": TEX_REFERENCE_PROJECTION_POLICY_VERSION,
        },
        "reference_resolution_profile": REFERENCE_RESOLUTION_PROFILE,
        "review_population_policy": {
            "fuzzy_threshold_review_band": FUZZY_THRESHOLD_REVIEW_BAND,
            "long_statement_min_chars": 500,
            "template_source_name_markers": ["template", "sample", "example"],
        },
    }


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _strict_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _source_span(row: Mapping[str, Any], index: int) -> TexSourceSpan:
    """Supply a contract-only span for legacy rows with explicitly unknown evidence."""

    line = _strict_int(row.get("line_number")) or index + 1
    reported_source_file = row.get("source_file_rel") or row.get("source_file")
    return TexSourceSpan(
        source_file=(
            str(reported_source_file)
            if isinstance(reported_source_file, str) and reported_source_file
            else "__legacy_source_span_unknown__.tex"
        ),
        char_start=index * 2,
        char_end=index * 2 + 1,
        line_start=line,
        line_end=line,
    )


def _legacy_tex_result(payload: Mapping[str, Any]) -> TexExtractionResult:
    """Adapt historical rows without claiming source-root or span provenance."""

    rows = payload.get("statements")
    if not isinstance(rows, list):
        raise ValueError("historical TeX artifact requires a statements array")
    statements: list[TexStatement] = []
    mentions: list[TexReferenceMention] = []
    targets: dict[int, TexReferenceTarget] = {}

    for index, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping):
            raise ValueError("historical TeX statement row must be an object")
        tex_id = f"legacy-tex-statement-{index}"
        mention_ids: list[str] = []
        raw_references = raw_row.get("references")
        if isinstance(raw_references, list):
            for reference_index, raw_reference in enumerate(raw_references):
                if not isinstance(raw_reference, Mapping):
                    continue
                mention_id = f"legacy-tex-reference-{index}-{reference_index}"
                mention_ids.append(mention_id)
                target_index = _strict_int(raw_reference.get("target_index"))
                target_ids: tuple[str, ...] = ()
                status = "unlinked"
                if (
                    raw_reference.get("target_collection") == "statements"
                    and target_index is not None
                    and 0 <= target_index < len(rows)
                ):
                    target = targets.setdefault(
                        target_index,
                        TexReferenceTarget(
                            target_id=f"legacy-tex-target-{target_index}",
                            target_kind="statement",
                            display_number=(
                                str(raw_reference.get("target"))
                                if raw_reference.get("target") is not None
                                else None
                            ),
                            statement_id=f"legacy-tex-statement-{target_index}",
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
                proof_candidate_ids=(),
                reference_mention_ids=tuple(mention_ids),
            )
        )

    aux_compile = payload.get("aux_compile")
    aux_available = (
        isinstance(aux_compile, Mapping) and aux_compile.get("available") is True
    )
    return TexExtractionResult(
        schema_version=TEX_EXTRACTION_SCHEMA_VERSION,
        status="available",
        selected_root=None,
        reachable_files=(),
        alternative_roots=(),
        source_tree_hash=None,
        statements=tuple(statements),
        proof_candidates=(),
        reference_mentions=tuple(mentions),
        reference_targets=tuple(targets[index] for index in sorted(targets)),
        aux=AuxCompilationResult(
            status="available" if aux_available else "unavailable",
            had_errors=(
                bool(aux_compile.get("had_errors"))
                if isinstance(aux_compile, Mapping)
                else False
            ),
            metadata={
                "evidence_state": "unknown",
                "compiler_identity": "historical-aux-adapter-v1",
                "aux_parser_version": "unknown",
            },
        ),
    )


def _llm_statements(payload: Mapping[str, Any]) -> list[FlattenedStatementPayload]:
    rows = payload.get("statements")
    if not isinstance(rows, list):
        raise ValueError("resolved LLM artifact requires a statements array")
    output: list[FlattenedStatementPayload] = []
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"resolved LLM statement {position} must be an object")
        payload_row = dict(row)
        payload_row["index"] = position
        payload_row.setdefault("part_file", "__historical_resolved__.json")
        payload_row.setdefault("part_statement_index", position)
        output.append(cast(FlattenedStatementPayload, payload_row))
    return output


def _llm_spans(
    statements: Sequence[Mapping[str, Any]], markdown: str
) -> dict[int, tuple[int, int] | None]:
    """Adapt persisted offsets, falling back to the production span locator."""

    spans: dict[int, tuple[int, int] | None] = {}
    for index, statement in enumerate(statements):
        start = _strict_int(statement.get("markdown_start_offset"))
        end = _strict_int(statement.get("markdown_end_offset"))
        text = statement.get("statement")
        if (
            start is not None
            and end is not None
            and isinstance(text, str)
            and markdown[start:end] == text
        ):
            spans[index] = (start, end)
            continue
        if not isinstance(text, str) or not text:
            spans[index] = None
            continue
        spans[index] = locate_statement_span(
            extraction_part=None,
            document_markdown=markdown,
            statement_text=text,
        ).document_span
    return spans


def _paper_id(resolved_path: Path) -> str:
    for parent in resolved_path.parents:
        if (parent / f"{parent.name}.md").is_file():
            return parent.name
    return resolved_path.parents[3].name


def _unique_path(paths: Sequence[Path], *, description: str) -> Path:
    if not paths:
        raise FileNotFoundError(f"missing {description}")
    ordered = sorted(paths, key=lambda path: (len(path.parts), path.as_posix()))
    if len(ordered) > 1:
        raise ValueError(f"ambiguous {description}")
    return ordered[0]


def _logical_path(path: Path, roots: Sequence[Path]) -> str:
    resolved = path.resolve()
    candidates = [
        (root.name, resolved.relative_to(root.resolve()).as_posix())
        for root in roots
        if resolved.is_relative_to(root.resolve())
    ]
    if not candidates:
        raise ValueError("input artifact is outside configured corpus roots")
    root_name, relative = sorted(candidates)[0]
    return f"{root_name}/{relative}"


def _artifact(
    *, paper_id: str, role: str, path: Path | None, roots: Sequence[Path]
) -> InputArtifact:
    if path is None:
        return InputArtifact(paper_id, role, None, None, "missing")
    return InputArtifact(
        paper_id,
        role,
        _logical_path(path, roots),
        sha256_hex(path.read_bytes()),
        "available",
    )


def _load_tex_evidence(
    *,
    tex_path: Path | None,
    source_archive_path: Path | None,
) -> tuple[TexExtractionResult, SourceGraphEvidence, str]:
    if source_archive_path is None:
        if tex_path is None:
            raise ValueError(
                "TeX evaluation requires a source archive or legacy artifact"
            )
        legacy_payload = _load_object(tex_path)
        return (
            _legacy_tex_result(legacy_payload),
            SourceGraphEvidence(
                state="unknown",
                result_status=None,
                selected_root=None,
                reachable_files=None,
                alternative_roots=None,
                source_tree_hash=None,
                reason="historical statement artifact lacks canonical source-root evidence",
            ),
            "legacy",
        )
    with tempfile.TemporaryDirectory(prefix="reconciliation-evidence-") as raw:
        result = extract_tex_source(
            source_archive_path,
            Path(raw),
            source_artifact_hash=sha256_hex(source_archive_path.read_bytes()),
        )
    return (
        result,
        SourceGraphEvidence(
            state="actual",
            result_status=result.status,
            selected_root=result.selected_root,
            reachable_files=tuple(result.reachable_files),
            alternative_roots=tuple(result.alternative_roots),
            source_tree_hash=result.source_tree_hash,
            reason=None,
        ),
        "canonical_archive",
    )


def _admission_neutral_decisions(result: ReconciliationResult) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for decision in result.tex_results:
        payload = asdict(decision)
        payload.pop("final_index", None)
        payload.pop("admitted", None)
        payload["reasons"] = [
            reason
            for reason in payload["reasons"]
            if reason != "automatic recovery disabled by rollout policy"
        ]
        output.append(payload)
    return output


def _proposed_plan_payload(result: ReconciliationResult) -> dict[str, object]:
    return {
        "plan_identity": result.plan_identity,
        "proposed_statements": list(result.proposed_statements),
        "proposed_tex_index_to_final_index": list(
            result.proposed_tex_index_to_final_index
        ),
        "tex_results": _admission_neutral_decisions(result),
        "unowned_proofs": [asdict(proof) for proof in result.unowned_proofs],
    }


def _assert_shared_virtual_plan(
    diagnostics: ReconciliationResult, enabled: ReconciliationResult
) -> str:
    diagnostic_payload = _proposed_plan_payload(diagnostics)
    enabled_payload = _proposed_plan_payload(enabled)
    if diagnostic_payload != enabled_payload:
        raise ValueError("diagnostics and enabled reconciliation plans differ")
    return canonical_json_sha256(diagnostic_payload, ensure_ascii=False)


def _project_virtual_plan(
    *,
    enabled_reconciliation: ReconciliationResult,
    tex_result: TexExtractionResult,
) -> TexReferenceProjectionResult | None:
    """Narrow integration seam for todo 1189's proposed-plan projection API."""

    if tex_result.status not in {"available", "partial"}:
        return None
    resolved = resolve_references(
        enabled_reconciliation.statements,
        bbox_index=None,
        **REFERENCE_RESOLUTION_PROFILE,
    )
    projection = project_reconciled_tex_statement_reference_edges(
        resolved.statements,
        tex_result=tex_result,
        reconciliation=enabled_reconciliation,
    )
    if (
        projection.schema_version != TEX_REFERENCE_PROJECTION_SCHEMA_VERSION
        or projection.policy_version != TEX_REFERENCE_PROJECTION_POLICY_VERSION
    ):
        raise ValueError("reference projection returned unexpected version provenance")
    return projection


def _source_identity_payload(
    *,
    tex_result: TexExtractionResult,
    source_mode: str,
    legacy_tex_sha256: str,
    kind: str,
    index: int,
    raw_text: str,
    source_id: str,
    span: TexSourceSpan,
    document_position: object,
) -> dict[str, object]:
    if source_mode == "legacy":
        return {
            "evidence_state": "unknown",
            "legacy_artifact_sha256": legacy_tex_sha256,
            "legacy_row_index": index,
            "source_id": source_id,
            "raw_text_sha256": sha256_hex(raw_text),
        }
    return {
        "evidence_state": "actual",
        "source_tree_hash": tex_result.source_tree_hash,
        "source_id": source_id,
        "span": asdict(span),
        "document_position": (
            asdict(document_position) if document_position is not None else None
        ),
        "raw_text_sha256": sha256_hex(raw_text),
        "source_kind": kind,
    }


def _statement_categories(
    decision: object,
    statement: TexStatement,
    *,
    policy: ReconciliationPolicy,
) -> tuple[str, ...]:
    row = cast(Any, decision)
    categories: set[str] = set()
    if row.classification == "recovered" and row.proposed_final_index is not None:
        categories.add("proposed_recovery")
    if row.type_conflict is not None:
        categories.add("type_conflict")
    if row.classification == "ambiguous":
        categories.add("ambiguous")
    method = row.matching_method or ""
    if method.startswith("fuzzy"):
        categories.add("fuzzy_match")
        if row.scores is not None:
            margins = [
                abs(row.scores.composite - policy.duplicate_min_composite),
                abs(row.scores.multiset_recall - policy.duplicate_min_recall),
                abs(row.scores.multiset_precision - policy.duplicate_min_precision),
                abs(row.scores.ordered_similarity - policy.duplicate_min_order),
                abs(row.scores.character_similarity - policy.duplicate_min_char),
                abs(row.scores.length_ratio - policy.duplicate_min_length_ratio),
                abs(row.scores.length_ratio - policy.duplicate_max_length_ratio),
            ]
            if row.ambiguity_margin is not None:
                margins.append(
                    abs(row.ambiguity_margin - policy.duplicate_ambiguity_margin)
                )
            if min(margins) <= FUZZY_THRESHOLD_REVIEW_BAND:
                categories.add("fuzzy_threshold_boundary")
    if "reordered" in method:
        categories.add("reordered")
    if len(statement.raw_tex) >= 500 or any(
        marker in statement.raw_tex
        for marker in (
            r"\begin{enumerate}",
            r"\begin{itemize}",
            r"\begin{equation}",
            r"\begin{align}",
            r"\[",
        )
    ):
        categories.add("long_list_or_equation")
    reasons = " ".join(row.reasons).casefold()
    if "truncat" in reasons or (
        row.scores is not None
        and row.scores.length_ratio < policy.location_min_length_ratio
    ):
        categories.add("truncated_rejection")
    if any(marker in reasons for marker in ("overlap", "conflict", "claimant")) or (
        method == "ocr_span_overlap"
    ):
        categories.add("overlap_decision")
    if row.classification in {"ambiguous", "excluded"} and any(
        marker in reasons for marker in ("candidate", "multiple", "competing", "claim")
    ):
        categories.add("repeated_or_competing_candidate")
    source_name = statement.span.source_file.casefold()
    if any(marker in source_name for marker in ("template", "sample", "example")):
        categories.add("template_contamination_candidate")
    return tuple(sorted(categories))


def _verifier_by_legacy_index(verifier: Mapping[str, Any] | None) -> dict[int, object]:
    if verifier is None:
        return {}
    matches = verifier.get("matches")
    if not isinstance(matches, list):
        return {}
    output: dict[int, object] = {}
    for row in matches:
        if not isinstance(row, Mapping):
            continue
        gold_index = _strict_int(row.get("gold_index"))
        if gold_index is None or gold_index <= 0 or gold_index - 1 in output:
            continue
        output[gold_index - 1] = dict(row)
    return output


def _statement_review_rows(
    *,
    paper_id: str,
    markdown: str,
    tex_result: TexExtractionResult,
    source_mode: str,
    legacy_tex_sha256: str,
    reconciliation: ReconciliationResult,
    policy: ReconciliationPolicy,
    verifier: Mapping[str, Any] | None,
) -> list[ReviewEvidenceRow]:
    verifier_rows = (
        _verifier_by_legacy_index(verifier) if source_mode == "legacy" else {}
    )
    output: list[ReviewEvidenceRow] = []
    for decision in reconciliation.tex_results:
        statement = tex_result.statements[decision.tex_index]
        categories = _statement_categories(decision, statement, policy=policy)
        if not categories:
            continue
        source_payload = _source_identity_payload(
            tex_result=tex_result,
            source_mode=source_mode,
            legacy_tex_sha256=legacy_tex_sha256,
            kind="statement",
            index=decision.tex_index,
            raw_text=statement.raw_tex,
            source_id=statement.tex_id,
            span=statement.span,
            document_position=statement.document_position,
        )
        source_identity = build_source_identity(
            source_kind="statement", source_payload=source_payload
        )
        decision_payload = asdict(decision)
        if (
            decision.markdown_start_offset is not None
            and decision.markdown_end_offset is not None
        ):
            decision_payload["ocr_slice_sha256"] = sha256_hex(
                markdown[decision.markdown_start_offset : decision.markdown_end_offset]
            )
        else:
            decision_payload["ocr_slice_sha256"] = None
        decision_identity = build_decision_identity(
            decision_kind="statement",
            plan_identity=reconciliation.plan_identity,
            decision_payload=decision_payload,
        )
        row_id = build_review_row_identity(
            paper_id=paper_id,
            decision_kind="statement",
            source_identity=source_identity,
            decision_identity=decision_identity,
        )
        verifier_evidence: object
        if source_mode == "legacy" and decision.tex_index in verifier_rows:
            verifier_evidence = {
                "state": "compatible",
                "match": verifier_rows[decision.tex_index],
            }
        else:
            verifier_evidence = {
                "state": "unknown",
                "reason": (
                    "canonical extraction identities are not proven equivalent to legacy verifier rows"
                    if source_mode != "legacy"
                    else "verifier row unavailable"
                ),
            }
        output.append(
            ReviewEvidenceRow(
                row_id=row_id,
                kind="statement",
                paper_id=paper_id,
                source_identity=source_identity,
                decision_identity=decision_identity,
                categories=categories,
                required_review_fields=REQUIRED_REVIEW_FIELDS["statement"],
                decision=decision_payload,
                context={
                    "source_identity_evidence": source_payload,
                    "tex_excerpt": statement.raw_tex[:500],
                    "verifier_evidence": verifier_evidence,
                },
            )
        )
    return output


def _proof_review_rows(
    *,
    paper_id: str,
    tex_result: TexExtractionResult,
    source_mode: str,
    legacy_tex_sha256: str,
    reconciliation: ReconciliationResult,
) -> list[ReviewEvidenceRow]:
    proof_by_id = {proof.proof_id: proof for proof in tex_result.proof_candidates}
    statement_offsets = {
        row.tex_id: (row.markdown_start_offset, row.markdown_end_offset)
        for row in reconciliation.tex_results
    }
    statement_intervals: list[tuple[str, int, int]] = [
        (
            row.tex_id,
            cast(int, row.markdown_start_offset),
            cast(int, row.markdown_end_offset),
        )
        for row in reconciliation.tex_results
        if row.markdown_start_offset is not None and row.markdown_end_offset is not None
    ]
    decisions = [
        proof for statement in reconciliation.tex_results for proof in statement.proofs
    ] + list(reconciliation.unowned_proofs)
    output: list[ReviewEvidenceRow] = []
    for outcome in decisions:
        proof = proof_by_id[outcome.proof_id]
        categories = {outcome.classification}
        if outcome.location_method != "heading":
            categories.add("headingless")
        owner_offsets = statement_offsets.get(outcome.owner_tex_id or "")
        if (
            owner_offsets is not None
            and owner_offsets[1] is not None
            and any(
                tex_id != outcome.owner_tex_id
                and start >= owner_offsets[1]
                and outcome.markdown_start_offset is not None
                and end <= outcome.markdown_start_offset
                for tex_id, start, end in statement_intervals
            )
        ):
            categories.add("delayed")
        source_payload = _source_identity_payload(
            tex_result=tex_result,
            source_mode=source_mode,
            legacy_tex_sha256=legacy_tex_sha256,
            kind="proof",
            index=proof.source_order,
            raw_text=proof.raw_tex,
            source_id=proof.proof_id,
            span=proof.span,
            document_position=proof.document_position,
        )
        source_identity = build_source_identity(
            source_kind="proof", source_payload=source_payload
        )
        decision_payload = asdict(outcome)
        decision_identity = build_decision_identity(
            decision_kind="proof",
            plan_identity=reconciliation.plan_identity,
            decision_payload=decision_payload,
        )
        output.append(
            ReviewEvidenceRow(
                row_id=build_review_row_identity(
                    paper_id=paper_id,
                    decision_kind="proof",
                    source_identity=source_identity,
                    decision_identity=decision_identity,
                ),
                kind="proof",
                paper_id=paper_id,
                source_identity=source_identity,
                decision_identity=decision_identity,
                categories=tuple(sorted(categories)),
                required_review_fields=REQUIRED_REVIEW_FIELDS["proof"],
                decision=decision_payload,
                context={
                    "source_identity_evidence": source_payload,
                    "tex_excerpt": proof.raw_tex[:500],
                },
            )
        )
    return output


def _reference_review_rows(
    *,
    paper_id: str,
    tex_result: TexExtractionResult,
    source_mode: str,
    legacy_tex_sha256: str,
    reconciliation: ReconciliationResult,
    projection: TexReferenceProjectionResult | None,
) -> list[ReviewEvidenceRow]:
    if projection is None:
        return []
    mention_by_id = {
        mention.mention_id: mention for mention in tex_result.reference_mentions
    }
    output: list[ReviewEvidenceRow] = []
    for index, decision in enumerate(projection.decisions):
        mention = mention_by_id.get(decision.mention_id)
        if mention is None:
            raise ValueError("projection decision names an unknown TeX mention")
        source_payload = _source_identity_payload(
            tex_result=tex_result,
            source_mode=source_mode,
            legacy_tex_sha256=legacy_tex_sha256,
            kind="reference",
            index=index,
            raw_text=mention.raw_tex,
            source_id=mention.mention_id,
            span=mention.span,
            document_position=mention.document_position,
        )
        source_payload["owner_kind"] = mention.owner_kind
        source_payload["owner_id"] = mention.owner_id
        source_payload["target_ids"] = list(mention.target_ids)
        source_identity = build_source_identity(
            source_kind="reference", source_payload=source_payload
        )
        decision_payload = asdict(decision)
        decision_payload["projection_schema_version"] = projection.schema_version
        decision_payload["projection_policy_version"] = projection.policy_version
        decision_identity = build_decision_identity(
            decision_kind="reference",
            plan_identity=reconciliation.plan_identity,
            decision_payload=decision_payload,
        )
        output.append(
            ReviewEvidenceRow(
                row_id=build_review_row_identity(
                    paper_id=paper_id,
                    decision_kind="reference",
                    source_identity=source_identity,
                    decision_identity=decision_identity,
                ),
                kind="reference",
                paper_id=paper_id,
                source_identity=source_identity,
                decision_identity=decision_identity,
                categories=(f"reference_{decision.decision}",),
                required_review_fields=REQUIRED_REVIEW_FIELDS["reference"],
                decision=decision_payload,
                context={
                    "source_identity_evidence": source_payload,
                    "raw_tex_excerpt": mention.raw_tex[:500],
                },
            )
        )
    return output


def _evaluate_paper(
    *,
    paper_id: str,
    tex_path: Path | None,
    source_archive_path: Path | None,
    markdown_path: Path,
    resolved_path: Path,
    verifier_path: Path | None,
    roots: Sequence[Path],
    policy: ReconciliationPolicy,
) -> tuple[dict[str, Any], list[ReviewEvidenceRow], list[InputArtifact]]:
    llm_payload = _load_object(resolved_path)
    markdown = markdown_path.read_text(encoding="utf-8")
    tex_result, source_evidence, source_mode = _load_tex_evidence(
        tex_path=tex_path,
        source_archive_path=source_archive_path,
    )
    llm = _llm_statements(llm_payload)
    spans = _llm_spans(llm, markdown)
    diagnostics = reconcile_statements(
        llm,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans=spans,
        policy=policy,
    )
    enabled = reconcile_statements(
        llm,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans=spans,
        policy=replace(policy, automatic_recovery_enabled=True),
    )
    proposed_plan_hash = _assert_shared_virtual_plan(diagnostics, enabled)
    projection = _project_virtual_plan(
        enabled_reconciliation=enabled,
        tex_result=tex_result,
    )
    verifier = _load_object(verifier_path) if verifier_path is not None else None
    legacy_tex_sha256 = (
        sha256_hex(tex_path.read_bytes()) if tex_path is not None else ""
    )
    rows = [
        *_statement_review_rows(
            paper_id=paper_id,
            markdown=markdown,
            tex_result=tex_result,
            source_mode=source_mode,
            legacy_tex_sha256=legacy_tex_sha256,
            reconciliation=diagnostics,
            policy=policy,
            verifier=verifier,
        ),
        *(
            _proof_review_rows(
                paper_id=paper_id,
                tex_result=tex_result,
                source_mode=source_mode,
                legacy_tex_sha256=legacy_tex_sha256,
                reconciliation=diagnostics,
            )
            if source_mode == "canonical_archive"
            else []
        ),
        *_reference_review_rows(
            paper_id=paper_id,
            tex_result=tex_result,
            source_mode=source_mode,
            legacy_tex_sha256=legacy_tex_sha256,
            reconciliation=diagnostics,
            projection=projection,
        ),
    ]
    artifacts = [
        _artifact(paper_id=paper_id, role="legacy_tex", path=tex_path, roots=roots),
        _artifact(
            paper_id=paper_id,
            role="source_archive",
            path=source_archive_path,
            roots=roots,
        ),
        _artifact(
            paper_id=paper_id, role="ocr_markdown", path=markdown_path, roots=roots
        ),
        _artifact(
            paper_id=paper_id, role="resolved_llm", path=resolved_path, roots=roots
        ),
        _artifact(paper_id=paper_id, role="verifier", path=verifier_path, roots=roots),
    ]
    report = {
        "paper_id": paper_id,
        "source_mode": source_mode,
        "source_graph_evidence": source_evidence.to_payload(),
        "tex_statement_count": len(tex_result.statements),
        "llm_statement_count": len(llm),
        "final_statement_count": len(diagnostics.statements),
        "proposed_statement_count": len(diagnostics.proposed_statements),
        "reconciliation_identity": diagnostics.identity,
        "plan_identity": diagnostics.plan_identity,
        "proposed_plan_hash": proposed_plan_hash,
        "reconciliation_totals": asdict(diagnostics.totals),
        "proof_classifications": dict(
            sorted(
                Counter(
                    proof.classification
                    for statement in diagnostics.tex_results
                    for proof in statement.proofs
                ).items()
            )
        ),
        "proof_decision_evidence": {
            "state": (
                "actual" if source_mode == "canonical_archive" else "not_evaluated"
            ),
            "reason": (
                None
                if source_mode == "canonical_archive"
                else "legacy artifacts do not preserve canonical proof spans or ownership"
            ),
        },
        "reference_projection_schema_version": (
            projection.schema_version if projection is not None else None
        ),
        "reference_projection_policy_version": (
            projection.policy_version if projection is not None else None
        ),
        "reference_projection_totals": (
            asdict(projection.totals) if projection is not None else None
        ),
        "verifier_evidence_state": (
            "unknown"
            if verifier is None
            else "individual_rows_available"
            if source_mode == "legacy"
            else "incompatible_source_identity"
        ),
    }
    return report, rows, artifacts


def _population_payload(rows: Sequence[ReviewEvidenceRow]) -> dict[str, object]:
    by_kind = Counter(row.kind for row in rows)
    by_category = Counter(category for row in rows for category in row.categories)
    proposal_ids = sorted(
        row.row_id
        for row in rows
        if row.kind == "statement"
        and row.decision.get("classification") == "recovered"
        and row.decision.get("proposed_final_index") is not None
    )
    return {
        "row_count": len(rows),
        "by_kind": dict(sorted(by_kind.items())),
        "by_category": dict(sorted(by_category.items())),
        "proposed_recovery_count": len(proposal_ids),
        "proposed_recovery_row_ids_hash": canonical_json_sha256(proposal_ids),
    }


def evaluate_corpus(
    *,
    data_root: Path,
    processed_data_root: Path,
    processed_output_root: Path,
    model: str = "GLM-5",
    paper_ids: Sequence[str] = (),
    limit: int | None = None,
    inventory_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = replace(
        ReconciliationPolicy(),
        automatic_recovery_enabled=False,
    )
    roots = (data_root, processed_data_root, processed_output_root)
    resolved_paths = sorted(
        processed_output_root.glob(f"**/llm_output/{model}/resolved_statements.json")
    )
    resolved_by_paper: dict[str, Path] = {}
    for path in resolved_paths:
        paper_id = _paper_id(path)
        if paper_id in resolved_by_paper:
            raise ValueError(f"multiple resolved LLM artifacts found for {paper_id}")
        resolved_by_paper[paper_id] = path
    discovered_paper_ids = sorted({_paper_id(path) for path in resolved_paths})
    requested_papers = frozenset(paper_ids)
    if requested_papers:
        resolved_paths = [
            path for path in resolved_paths if _paper_id(path) in requested_papers
        ]
    if limit is not None:
        if limit < 0:
            raise ValueError("evaluation limit must be non-negative")
        resolved_paths = resolved_paths[:limit]

    paper_reports: list[dict[str, Any]] = []
    review_rows: list[ReviewEvidenceRow] = []
    input_artifacts: list[InputArtifact] = []
    skipped: list[dict[str, str]] = []
    selected_paper_ids: list[str] = []
    for missing_paper_id in sorted(requested_papers - set(discovered_paper_ids)):
        skipped.append(
            {
                "paper_id": missing_paper_id,
                "reason": "requested paper has no resolved LLM artifact",
            }
        )
    for resolved_path in resolved_paths:
        paper_id = _paper_id(resolved_path)
        selected_paper_ids.append(paper_id)
        tex_candidates = list(data_root.glob(f"**/{paper_id}/statements.json"))
        markdown_candidates = list(processed_data_root.glob(f"**/{paper_id}.md"))
        tex_path = (
            _unique_path(tex_candidates, description=f"TeX artifact for {paper_id}")
            if tex_candidates
            else None
        )
        markdown_path = (
            _unique_path(
                markdown_candidates, description=f"OCR Markdown for {paper_id}"
            )
            if markdown_candidates
            else None
        )
        archive_candidates = list(
            data_root.glob(f"**/{paper_id}/{paper_id}_source.tar.gz")
        )
        source_archive_path = (
            _unique_path(
                archive_candidates, description=f"source archive for {paper_id}"
            )
            if archive_candidates
            else None
        )
        verifier_candidates = list(
            processed_output_root.glob(
                f"**/{paper_id}/**/llm_output/{model}/verification_report.json"
            )
        )
        verifier_path = (
            _unique_path(verifier_candidates, description=f"verifier for {paper_id}")
            if verifier_candidates
            else None
        )
        if markdown_path is None or (tex_path is None and source_archive_path is None):
            input_artifacts.extend(
                (
                    _artifact(
                        paper_id=paper_id,
                        role="legacy_tex",
                        path=tex_path,
                        roots=roots,
                    ),
                    _artifact(
                        paper_id=paper_id,
                        role="source_archive",
                        path=source_archive_path,
                        roots=roots,
                    ),
                    _artifact(
                        paper_id=paper_id,
                        role="ocr_markdown",
                        path=markdown_path,
                        roots=roots,
                    ),
                    _artifact(
                        paper_id=paper_id,
                        role="resolved_llm",
                        path=resolved_path,
                        roots=roots,
                    ),
                    _artifact(
                        paper_id=paper_id,
                        role="verifier",
                        path=verifier_path,
                        roots=roots,
                    ),
                )
            )
            missing_roles = [
                role
                for role, path in (
                    ("ocr_markdown", markdown_path),
                    (
                        "tex_source",
                        source_archive_path
                        if source_archive_path is not None
                        else tex_path,
                    ),
                )
                if path is None
            ]
            skipped.append(
                {
                    "paper_id": paper_id,
                    "reason": f"missing required artifacts: {','.join(missing_roles)}",
                }
            )
            continue
        paper_report, paper_rows, artifacts = _evaluate_paper(
            paper_id=paper_id,
            tex_path=tex_path,
            source_archive_path=source_archive_path,
            markdown_path=markdown_path,
            resolved_path=resolved_path,
            verifier_path=verifier_path,
            roots=roots,
            policy=policy,
        )
        paper_reports.append(paper_report)
        review_rows.extend(paper_rows)
        input_artifacts.extend(artifacts)

    ordered_rows = sorted(review_rows, key=lambda row: row.row_id)
    ordered_artifacts = sorted(
        input_artifacts,
        key=lambda row: (row.paper_id, row.role, row.logical_path or ""),
    )
    inventory = (
        {
            "state": "available",
            "logical_name": inventory_path.name,
            "sha256": sha256_hex(inventory_path.read_bytes()),
        }
        if inventory_path is not None
        else {"state": "not_evaluated", "logical_name": None, "sha256": None}
    )
    versions = _version_manifest(policy)
    unsigned_manifest: dict[str, object] = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "policy_version": EVALUATION_POLICY_VERSION,
        "automatic_recovery_enabled": False,
        "versions": versions,
        "corpus_definition": {
            "model": model,
            "requested_paper_ids": sorted(requested_papers),
            "limit": limit,
            "discovered_paper_ids": discovered_paper_ids,
            "selected_paper_ids": selected_paper_ids,
            "inventory": inventory,
        },
        "input_artifacts": [row.to_payload() for row in ordered_artifacts],
        "papers": sorted(paper_reports, key=lambda row: row["paper_id"]),
        "skipped": sorted(skipped, key=lambda row: row["paper_id"]),
        "populations": _population_payload(ordered_rows),
        "rows": [row.to_payload() for row in ordered_rows],
    }
    manifest = finalize_manifest(unsigned_manifest)
    report = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "policy_version": EVALUATION_POLICY_VERSION,
        "manifest_hash": manifest["manifest_hash"],
        "automatic_recovery_enabled": False,
        "paper_count": len(paper_reports),
        "skipped_count": len(skipped),
        "unknown_source_evidence_count": sum(
            paper["source_graph_evidence"]["state"] != "actual"
            for paper in paper_reports
        ),
        "populations": manifest["populations"],
        "papers": manifest["papers"],
        "skipped": manifest["skipped"],
    }
    return report, manifest


def build_label_template(manifest: Mapping[str, Any]) -> dict[str, object]:
    """Return a non-gating blank label file bound to one exact manifest."""

    rows = manifest.get("rows")
    if not isinstance(rows, list) or not isinstance(manifest.get("manifest_hash"), str):
        raise ValueError("label template requires a finalized evidence manifest")
    return {
        "schema_version": LABEL_SCHEMA_VERSION,
        "evaluator_schema_version": manifest.get("schema_version"),
        "evaluator_policy_version": manifest.get("policy_version"),
        "manifest_hash": manifest["manifest_hash"],
        "rows": [
            {
                "row_id": row["row_id"],
                "kind": row["kind"],
                "review": {
                    field_name: None for field_name in row["required_review_fields"]
                },
            }
            for row in rows
            if isinstance(row, Mapping)
        ],
    }


def reviewed_recovery_gate(
    manifest: Mapping[str, Any],
    label_payload: Mapping[str, Any],
) -> dict[str, Any]:
    if manifest.get("policy_version") != EVALUATION_POLICY_VERSION:
        raise ValueError("evaluation manifest policy version mismatch")
    expected_policy = replace(
        ReconciliationPolicy(),
        automatic_recovery_enabled=False,
    )
    if manifest.get("versions") != _version_manifest(expected_policy):
        raise ValueError("evaluation manifest production version bundle mismatch")
    labels = validate_bound_labels(manifest, label_payload)
    rows = cast(list[Mapping[str, Any]], manifest["rows"])
    proposed = [
        row
        for row in rows
        if row.get("kind") == "statement"
        and isinstance(row.get("decision"), Mapping)
        and row["decision"].get("classification") == "recovered"
        and row["decision"].get("proposed_final_index") is not None
    ]
    reviews = [labels.reviews_by_row_id[cast(str, row["row_id"])] for row in proposed]
    correct = sum(review["correct"] for review in reviews)
    contamination = sum(
        review["correct"] and review["template_contamination"] for review in reviews
    )
    bad_spans = sum(
        review["correct"] and review["truncated_or_wrong_span"] for review in reviews
    )
    precision = correct / len(proposed) if proposed else 0.0
    passed = (
        bool(proposed)
        and correct * 100 >= len(proposed) * 99
        and contamination == 0
        and bad_spans == 0
    )
    proof_rows = sum(row.get("kind") == "proof" for row in rows)
    reference_rows = sum(row.get("kind") == "reference" for row in rows)
    proof_reviews = [
        labels.reviews_by_row_id[cast(str, row["row_id"])]
        for row in rows
        if row.get("kind") == "proof"
    ]
    reference_reviews = [
        labels.reviews_by_row_id[cast(str, row["row_id"])]
        for row in rows
        if row.get("kind") == "reference"
    ]
    papers = manifest.get("papers")
    unknown_source = (
        sum(
            isinstance(paper, Mapping)
            and isinstance(paper.get("source_graph_evidence"), Mapping)
            and paper["source_graph_evidence"].get("state") != "actual"
            for paper in papers
        )
        if isinstance(papers, list)
        else 0
    )
    return {
        "passed": passed,
        "manifest_hash": labels.manifest_hash,
        "proposed_count": len(proposed),
        "reviewed_count": len(proposed),
        "review_coverage": 1.0 if proposed else 0.0,
        "abstention_count": 0,
        "correct_count": correct,
        "false_positive_count": len(proposed) - correct,
        "precision": precision,
        "template_contamination_count": contamination,
        "truncated_or_wrong_span_count": bad_spans,
        "minimum_precision": MIN_REVIEWED_PRECISION,
        "manifest_review_row_count": len(rows),
        "proof_review_row_count": proof_rows,
        "reference_review_row_count": reference_rows,
        "proof_review_results": {
            "correct_count": sum(review["correct"] for review in proof_reviews),
            "incorrect_count": sum(not review["correct"] for review in proof_reviews),
            "ownership_incorrect_count": sum(
                not review["ownership_correct"] for review in proof_reviews
            ),
            "location_incorrect_count": sum(
                not review["location_correct"] for review in proof_reviews
            ),
            "contains_statement_text_count": sum(
                review["contains_statement_text"] for review in proof_reviews
            ),
        },
        "reference_review_results": {
            "correct_count": sum(review["correct"] for review in reference_reviews),
            "incorrect_count": sum(
                not review["correct"] for review in reference_reviews
            ),
            "source_identity_incorrect_count": sum(
                not review["source_identity_correct"] for review in reference_reviews
            ),
            "target_identity_incorrect_count": sum(
                not review["target_identity_correct"] for review in reference_reviews
            ),
            "correlation_incorrect_count": sum(
                not review["correlation_correct"] for review in reference_reviews
            ),
        },
        "unknown_source_evidence_count": unknown_source,
        "skipped_count": len(manifest.get("skipped", [])),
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
    parser.add_argument("--label-template-output", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--inventory", type=Path)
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
    outputs = [args.output, args.review_output]
    if args.label_template_output is not None:
        outputs.append(args.label_template_output)
    for output in outputs:
        _assert_output_outside_inputs(output, roots)
    report, manifest = evaluate_corpus(
        data_root=args.data_root,
        processed_data_root=args.processed_data_root,
        processed_output_root=args.processed_output_root,
        model=args.model,
        paper_ids=args.paper_id,
        limit=args.limit,
        inventory_path=args.inventory,
    )
    if args.labels is not None:
        report["reviewed_recovery_gate"] = reviewed_recovery_gate(
            manifest, _load_object(args.labels)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.review_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.review_output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.label_template_output is not None:
        args.label_template_output.parent.mkdir(parents=True, exist_ok=True)
        args.label_template_output.write_text(
            json.dumps(build_label_template(manifest), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
