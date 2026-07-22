"""Terminal adapter from canonical TeX facts to historical statements.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from doc_processing.tex_source.contracts import TexExtractionResult


def _target_identity(target) -> tuple[object, ...]:
    return (
        target.target_kind,
        target.latex_label,
        target.display_number,
        target.bibliography_key,
        target.citation_marker,
        target.source_file_rel,
        target.line_number,
    )


def _legacy_target_payload(target, *, index: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "index": index,
        "object_type": target.target_kind,
        "provenance": target.provenance or "source_registry",
    }
    if target.target_kind == "bibliography":
        payload.update(
            {
                "bib_key": target.bibliography_key,
                "citation_marker": target.citation_marker,
                "entry_text": target.raw_tex,
                "source_file": (
                    Path(target.source_file_rel).name
                    if target.source_file_rel
                    else None
                ),
                "source_file_rel": target.source_file_rel,
            }
        )
        return payload
    payload.update(
        {
            "latex_label": target.latex_label,
            "source_file": (
                Path(target.source_file_rel).name if target.source_file_rel else None
            ),
            "source_file_rel": target.source_file_rel,
            "line_number": target.line_number,
            "line_context": target.line_context,
            "content_excerpt": target.content_excerpt,
        }
    )
    if target.target_kind == "equation":
        payload["display_number"] = target.display_number
    return payload


def _legacy_mention_payload(mention) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "raw": mention.raw_tex,
        "kind": mention.kind,
        "citation": mention.citation,
        "target": None,
    }
    if mention.kind == "semantic":
        if mention.ref_type is not None:
            payload["citation_statement_type"] = mention.ref_type
        if mention.locator is not None:
            payload["citation_statement_number"] = mention.locator
            payload["citation_locator"] = mention.locator
        if mention.citation_statement_name is not None:
            payload["citation_statement_name"] = mention.citation_statement_name
        if len(mention.citation_items) > 1:
            payload["citation_items"] = list(mention.citation_items)
    if mention.locator is not None and mention.kind != "semantic":
        payload["target"] = mention.locator
    if mention.confidence_tier is not None:
        payload["confidence_tier"] = mention.confidence_tier
    payload["candidate_count"] = (
        0 if mention.resolution_status == "out_of_scope" else mention.candidate_count
    )
    payload["resolution_status"] = (
        mention.resolution_status
        if mention.resolution_status in {"linked", "out_of_scope"}
        else "unlinked"
    )
    payload["orphaned"] = mention.resolution_status != "linked"
    payload["orphan_reason"] = (
        None
        if mention.resolution_status == "linked"
        else "out_of_scope"
        if mention.resolution_status == "out_of_scope"
        else mention.resolution_reason
    )
    if mention.scope_reason is not None:
        payload["ref_scope"] = "non_math"
        payload["out_of_scope_reason"] = mention.scope_reason
    else:
        payload["ref_scope"] = "math"
        payload["out_of_scope_reason"] = None
    return payload


def legacy_payload_from_result(
    result: TexExtractionResult,
    *,
    paper_id: str,
) -> dict[str, Any]:
    proof_owner = {
        proof.proof_id: proof.ownership.owner_statement_id
        for proof in result.proof_candidates
        if proof.ownership.association_status == "associated"
    }
    statement_position = {
        statement.tex_id: index for index, statement in enumerate(result.statements)
    }
    target_by_id = {target.target_id: target for target in result.reference_targets}
    ref_objects: list[dict[str, Any]] = []
    ref_object_index_by_identity: dict[tuple[object, ...], int] = {}

    def intern_target(target) -> int:
        identity = _target_identity(target)
        target_index = ref_object_index_by_identity.get(identity)
        if target_index is None:
            target_index = len(ref_objects)
            ref_object_index_by_identity[identity] = target_index
            ref_objects.append(_legacy_target_payload(target, index=target_index))
        return target_index

    statements: list[dict[str, Any]] = []
    for index, statement in enumerate(result.statements):
        references: list[dict[str, Any]] = []
        for mention in result.reference_mentions:
            owner_statement_id = (
                proof_owner.get(mention.owner_id)
                if mention.owner_kind == "proof"
                else mention.owner_id
            )
            if owner_statement_id != statement.tex_id:
                continue
            payload = _legacy_mention_payload(mention)
            if mention.target_ids and mention.resolution_status == "linked":
                target = target_by_id[mention.target_ids[0]]
                if target.target_kind == "statement" and target.statement_id:
                    payload["target_collection"] = "statements"
                    payload["target_index"] = statement_position[target.statement_id]
                    payload["target"] = target.display_number
                else:
                    payload["target_collection"] = "ref_objects"
                    payload["target_index"] = intern_target(target)
                    payload["target"] = None
                payload["orphaned"] = False
                payload["orphan_reason"] = None
            else:
                payload["target_collection"] = None
                payload["target_index"] = None
            references.append(payload)
        proof = next(
            (
                candidate.raw_tex
                for candidate in result.proof_candidates
                if proof_owner.get(candidate.proof_id) == statement.tex_id
            ),
            None,
        )
        statements.append(
            {
                "index": index,
                "type": statement.canonical_type,
                "label": statement.latex_label,
                "display_number": statement.display_number,
                "statement": statement.raw_tex,
                "proof": proof,
                "source_file": Path(statement.span.source_file).name,
                "source_file_rel": statement.span.source_file,
                "line_number": (
                    statement.environment_span.line_start
                    if statement.environment_span is not None
                    else statement.span.line_start
                ),
                "references": references,
            }
        )

    return {
        "schema_version": result.schema_version,
        "paper_id": paper_id,
        "selected_root": result.selected_root,
        "source_files": [Path(path).name for path in result.reachable_files],
        "source_files_rel": list(result.reachable_files),
        "statements": statements,
        "ref_objects": ref_objects,
        "aux_compile": {
            "available": result.aux.mappings_available,
            "status": result.aux.status,
            "had_errors": result.aux.had_errors,
            **dict(result.aux.metadata),
        },
    }


__all__ = ["legacy_payload_from_result"]
