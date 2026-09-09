#!/usr/bin/env python3
"""Merge reference-audit part outputs back into resolver input payloads.

The merge writes GLM-compatible part JSON. Audit references are either treated
as authoritative, with text-supported citation extras preserved, or used only to
replace GLM internal references that are not supported by the statement surface.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    extract_citation_items,
    parse_absolute_reference,
    parse_equation_labels,
)
from doc_processing.latex_utils.references.policy import build_reference_policy
from ..llm_artifacts.model_paths import (
    llm_output_path_for_reference_audit,
    sanitize_model_name,
)
from doc_processing.tex_source.latex_utils.references.mentions import (
    TEXTUAL_LABEL_TOKEN,
)
from .reference_mentions import extract_references_from_text
from ..s04_llm_inference.runner_helpers import (
    collect_source_part_files,
)


def _canonical_ref(ref: dict[str, Any]) -> str:
    return json.dumps(ref, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


_WHITESPACE_RE = re.compile(r"\s+")
_BARE_CITATION_RE = re.compile(r"^\[[^\]]+\]$")
_LABEL_TOKEN_SPLIT_RE = re.compile(r"[.:]")


def _normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _citation_equivalence_key(ref: dict[str, Any]) -> tuple[str, str] | None:
    citation = _normalize_text(ref.get("citation"))
    raw = _normalize_text(ref.get("raw"))
    if not citation or not raw:
        return None
    return raw.casefold(), citation.casefold()


def _citation_item_set(ref: dict[str, Any]) -> set[str]:
    return {
        item.casefold()
        for item in extract_citation_items(ref.get("raw"), ref.get("citation"))
        if isinstance(item, str) and item.strip()
    }


def _is_bare_citation_text(value: Any) -> bool:
    return bool(_BARE_CITATION_RE.match(_normalize_text(value)))


def _text_for_statement(statement: dict[str, Any]) -> str:
    parts: list[str] = []
    for field_name in ("statement", "proof"):
        value = statement.get(field_name)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    return "\n".join(parts)


@dataclass(frozen=True)
class ParsedInternalReference:
    """Parsed internal reference shape whose support is checked separately."""

    category: str
    labels: tuple[str, ...]
    ref_type: str | None
    ref: dict[str, Any]
    order_index: int
    source_index: int

    @property
    def label_text(self) -> str:
        return "|".join(self.labels)


def _classify_internal_ref(
    ref: dict[str, Any], *, order_index: int, source_index: int
) -> ParsedInternalReference | None:
    citation = ref.get("citation")
    if isinstance(citation, str) and citation.strip():
        return None

    raw = ref.get("group_member_raw") or ref.get("raw")
    parsed_type, parsed_label = parse_absolute_reference(
        raw,
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label_canonical,
    )
    if parsed_type and parsed_label:
        return ParsedInternalReference(
            category="statement",
            labels=(parsed_label,),
            ref_type=parsed_type,
            ref=dict(ref),
            order_index=order_index,
            source_index=source_index,
        )

    equation_labels = tuple(
        parse_equation_labels(
            raw, normalize_reference_label_fn=normalize_reference_label_canonical
        )
    )
    if equation_labels:
        return ParsedInternalReference(
            category="equation",
            labels=equation_labels,
            ref_type=None,
            ref=dict(ref),
            order_index=order_index,
            source_index=source_index,
        )

    return None


def _surface_internal_refs(statement: dict[str, Any]) -> list[ParsedInternalReference]:
    """Extract the statement/proof surface forms that GLM internal refs must match."""
    text = _text_for_statement(statement)
    if not text:
        return []

    policy = build_reference_policy(
        "gold",
        enable_bracket_citations=False,
        textual_absolute_mode="guarded",
    )
    refs = extract_references_from_text(text, reference_policy=policy)
    matches: list[ParsedInternalReference] = []
    for idx, ref in enumerate(refs):
        if ref.get("_textual_grouped") and isinstance(ref.get("_parsed_type"), str):
            parsed_type = normalize_type(ref.get("_parsed_type"))
            if parsed_type:
                for raw_label in re.findall(
                    TEXTUAL_LABEL_TOKEN, str(ref.get("raw") or "")
                ):
                    normalized_label = normalize_reference_label_canonical(raw_label)
                    if not normalized_label:
                        continue
                    matches.append(
                        ParsedInternalReference(
                            category="statement",
                            labels=(normalized_label,),
                            ref_type=parsed_type,
                            ref=dict(ref),
                            order_index=len(matches),
                            source_index=idx,
                        )
                    )
                continue
        match = _classify_internal_ref(ref, order_index=len(matches), source_index=idx)
        if match is not None:
            matches.append(match)
    return matches


def _exact_surface_supported(
    candidate: ParsedInternalReference, surface_refs: list[ParsedInternalReference]
) -> bool:
    if candidate.category == "statement":
        return any(
            item.category == "statement"
            and item.ref_type == candidate.ref_type
            and item.labels == candidate.labels
            for item in surface_refs
        )
    return any(
        item.category == "equation" and item.labels == candidate.labels
        for item in surface_refs
    )


def _tokenize_label(label_text: str) -> list[str]:
    return [token for token in _LABEL_TOKEN_SPLIT_RE.split(label_text) if token]


def _shared_token_prefix_len(left: str, right: str) -> int:
    left_tokens = _tokenize_label(left)
    right_tokens = _tokenize_label(right)
    shared = 0
    for left_token, right_token in zip(left_tokens, right_tokens):
        if left_token != right_token:
            break
        shared += 1
    return shared


def _shared_char_prefix_len(left: str, right: str) -> int:
    shared = 0
    for left_char, right_char in zip(left, right):
        if left_char != right_char:
            break
        shared += 1
    return shared


def _candidate_score(
    failed_ref: ParsedInternalReference, candidate: ParsedInternalReference
) -> tuple[int, int, int, int]:
    failed_label = failed_ref.label_text
    candidate_label = candidate.label_text
    return (
        _shared_token_prefix_len(failed_label, candidate_label),
        _shared_char_prefix_len(failed_label, candidate_label),
        -abs(len(failed_label) - len(candidate_label)),
        -abs(failed_ref.order_index - candidate.order_index),
    )


def _pick_repair_candidate(
    failed_ref: ParsedInternalReference,
    candidates: list[ParsedInternalReference],
) -> ParsedInternalReference | None:
    """Return a unique nearby audit candidate, leaving ties unresolved."""
    if not candidates:
        return None

    best_candidate: ParsedInternalReference | None = None
    best_score: tuple[int, int, int, int] | None = None
    tie = False

    for candidate in candidates:
        score = _candidate_score(failed_ref, candidate)
        if best_score is None or score > best_score:
            best_candidate = candidate
            best_score = score
            tie = False
        elif score == best_score:
            tie = True

    if tie:
        return None
    return best_candidate


def repair_internal_references(
    statement: dict[str, Any],
    audited_references: list[dict[str, Any]] | None,
    *,
    audit_model: str,
    audit_status: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Check internal refs against text and attempt repairs using audit refs.

    This policy intentionally keeps GLM citation refs untouched. Internal
    statement/equation refs are supported when their normalized target appears
    in text extracted from the statement/proof surface. Unsupported refs remain
    when no unique repair is available and are counted as invalid_kept.
    """
    original_refs = statement.get("references")
    merged_refs = (
        [dict(ref) for ref in original_refs if isinstance(ref, dict)]
        if isinstance(original_refs, list)
        else []
    )
    surface_refs = _surface_internal_refs(statement)
    audit_available = isinstance(audited_references, list)

    repair_candidates: list[ParsedInternalReference] = []
    if audit_available:
        for idx, ref in enumerate(audited_references or []):
            if not isinstance(ref, dict):
                continue
            match = _classify_internal_ref(
                ref, order_index=len(repair_candidates), source_index=idx
            )
            if match is None:
                continue
            if _exact_surface_supported(match, surface_refs):
                repair_candidates.append(match)

    actions: list[dict[str, Any]] = []
    checked = 0
    valid_exact = 0
    replaced = 0
    invalid_kept = 0
    source_ref_order = 0

    for idx, ref in enumerate(merged_refs):
        match = _classify_internal_ref(
            ref, order_index=source_ref_order, source_index=idx
        )
        if match is None:
            continue
        source_ref_order += 1
        checked += 1

        base_action = {
            "source_ref_index": idx,
            "source_ref": dict(ref),
            "parsed_category": match.category,
            "parsed_label": match.label_text,
            "audit_available": audit_available,
        }
        if match.ref_type:
            base_action["parsed_type"] = match.ref_type

        if _exact_surface_supported(match, surface_refs):
            valid_exact += 1
            actions.append({**base_action, "action": "valid_exact"})
            continue

        candidates = [
            candidate
            for candidate in repair_candidates
            if candidate.category == match.category
            and (match.category != "statement" or candidate.ref_type == match.ref_type)
        ]
        replacement = _pick_repair_candidate(match, candidates)
        if replacement is not None:
            merged_refs[idx] = dict(replacement.ref)
            replaced += 1
            actions.append(
                {
                    **base_action,
                    "action": "replaced_with_audit",
                    "failure_reason": "source_internal_ref_not_surface_supported",
                    "replacement_audit_index": replacement.source_index,
                    "replacement_ref": dict(replacement.ref),
                }
            )
            continue

        invalid_kept += 1
        failure_reason = (
            "source_internal_ref_not_surface_supported_audit_unavailable"
            if not audit_available
            else "source_internal_ref_not_surface_supported_no_unique_repair_candidate"
        )
        actions.append(
            {
                **base_action,
                "action": "invalid_kept",
                "failure_reason": failure_reason,
            }
        )

    metadata = {
        "audit_status": audit_status,
        "audit_model": audit_model,
        "merge_policy": "glm_validate_internal",
        "internal_refs_checked": checked,
        "internal_refs_valid_exact": valid_exact,
        "internal_refs_replaced_from_audit": replaced,
        "internal_refs_invalid_kept": invalid_kept,
        "internal_ref_actions": actions,
    }
    if audit_available:
        metadata["audit_reference_count"] = len(audited_references or [])

    return merged_refs, metadata


def _is_citation_extra_candidate(ref: dict[str, Any]) -> bool:
    citation = ref.get("citation")
    return isinstance(citation, str) and bool(citation.strip())


def _citation_extra_is_text_supported(
    ref: dict[str, Any], statement: dict[str, Any]
) -> bool:
    text = _text_for_statement(statement)
    if not text:
        return False

    raw = ref.get("raw")
    if isinstance(raw, str) and raw.strip() and raw in text:
        return True

    citation = ref.get("citation")
    if isinstance(citation, str) and citation.strip() and citation in text:
        return True

    return False


def merge_statement_references(
    statement: dict[str, Any],
    audited_references: list[dict[str, Any]],
    *,
    include_citation_extras: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Use audit references as the primary list and append safe citation extras.

    Citation extras are a narrow compatibility bridge: original citation-bearing
    refs are retained only when their raw/citation text still appears in the
    statement and they are not duplicate citation items from the audit output.
    """
    merged_refs = [dict(ref) for ref in audited_references if isinstance(ref, dict)]
    seen = {_canonical_ref(ref) for ref in merged_refs}
    seen_citation_keys = {
        key
        for ref in merged_refs
        if isinstance(ref, dict)
        for key in [_citation_equivalence_key(ref)]
        if key is not None
    }
    seen_citations = {
        _normalize_text(ref.get("citation")).casefold()
        for ref in merged_refs
        if isinstance(ref, dict) and _normalize_text(ref.get("citation"))
    }
    audited_citation_items = {
        item
        for ref in audited_references
        if isinstance(ref, dict)
        for item in _citation_item_set(ref)
    }
    citation_extras: list[dict[str, Any]] = []

    if not include_citation_extras:
        return merged_refs, citation_extras

    original_refs = statement.get("references")
    if not isinstance(original_refs, list):
        return merged_refs, citation_extras

    for raw_ref in original_refs:
        if not isinstance(raw_ref, dict):
            continue
        if not _is_citation_extra_candidate(raw_ref):
            continue
        if not _citation_extra_is_text_supported(raw_ref, statement):
            continue

        key = _canonical_ref(raw_ref)
        if key in seen:
            continue
        citation_key = _citation_equivalence_key(raw_ref)
        if citation_key is not None and citation_key in seen_citation_keys:
            continue
        citation_items = _citation_item_set(raw_ref)
        if citation_items and citation_items.issubset(audited_citation_items):
            continue
        normalized_citation = _normalize_text(raw_ref.get("citation")).casefold()
        if (
            normalized_citation
            and _is_bare_citation_text(raw_ref.get("raw"))
            and normalized_citation in seen_citations
        ):
            continue

        ref_copy = dict(raw_ref)
        merged_refs.append(ref_copy)
        citation_extras.append(ref_copy)
        seen.add(key)
        if citation_key is not None:
            seen_citation_keys.add(citation_key)
        if normalized_citation:
            seen_citations.add(normalized_citation)

    return merged_refs, citation_extras


def build_output_part_path(source_part_file: Path, output_model: str) -> Path:
    llm_output_dir = source_part_file.parent.parent
    output_dir = llm_output_dir / sanitize_model_name(output_model)
    return output_dir / source_part_file.name


@dataclass(slots=True)
class MergeStats:
    parts_found: int = 0
    parts_written: int = 0
    parts_missing_audit: int = 0
    statements_total: int = 0
    statements_audited: int = 0
    statements_without_audit: int = 0
    statements_changed: int = 0
    citation_extras_appended: int = 0


def merge_part_file(
    source_part_file: Path,
    *,
    audit_model: str,
    output_model: str,
    merge_policy: str = "audit_authoritative",
    include_citation_extras: bool = True,
    annotate_merge: bool = True,
) -> dict[str, int]:
    stats = {
        "statements_total": 0,
        "statements_audited": 0,
        "statements_without_audit": 0,
        "statements_changed": 0,
        "citation_extras_appended": 0,
    }

    audit_path = llm_output_path_for_reference_audit(source_part_file, audit_model)
    output_part_file = build_output_part_path(source_part_file, output_model)
    output_part_file.parent.mkdir(parents=True, exist_ok=True)

    part_payload = json.loads(source_part_file.read_text(encoding="utf-8"))
    statements = part_payload.get("response")
    if not isinstance(statements, list):
        output_part_file.write_text(
            json.dumps(part_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return stats

    audit_by_index: dict[int, dict[str, Any]] = {}
    if audit_path.exists():
        audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
        for item in audit_payload.get("results", []):
            if not isinstance(item, dict):
                continue
            statement_index = item.get("statement_index")
            if isinstance(statement_index, int):
                audit_by_index[statement_index] = item

    merged_response: list[Any] = []
    for idx, item in enumerate(statements):
        if not isinstance(item, dict):
            merged_response.append(item)
            continue

        stats["statements_total"] += 1
        statement_copy = dict(item)
        audit_item = audit_by_index.get(idx)
        audited_refs = (
            audit_item.get("audited_references")
            if isinstance(audit_item, dict)
            else None
        )
        audit_status = (
            "applied" if isinstance(audited_refs, list) else "missing_or_invalid"
        )
        if merge_policy == "audit_authoritative" and not isinstance(audited_refs, list):
            stats["statements_without_audit"] += 1
            if annotate_merge:
                statement_copy["reference_merge"] = {
                    "audit_status": audit_status,
                    "audit_model": audit_model,
                    "merge_policy": merge_policy,
                    "citation_extra_count": 0,
                }
            merged_response.append(statement_copy)
            continue

        if isinstance(audited_refs, list):
            stats["statements_audited"] += 1
        else:
            stats["statements_without_audit"] += 1

        citation_extras: list[dict[str, Any]] = []
        if merge_policy == "audit_authoritative":
            merged_refs, citation_extras = merge_statement_references(
                statement_copy,
                audited_refs if isinstance(audited_refs, list) else [],
                include_citation_extras=include_citation_extras,
            )
            merge_metadata = None
            if annotate_merge:
                merge_metadata = {
                    "audit_status": audit_status,
                    "audit_model": audit_model,
                    "merge_policy": merge_policy,
                    "audit_reference_count": len(audited_refs)
                    if isinstance(audited_refs, list)
                    else 0,
                    "citation_extra_count": len(citation_extras),
                    "citation_extras": citation_extras,
                }
        elif merge_policy == "glm_validate_internal":
            merged_refs, merge_metadata = repair_internal_references(
                statement_copy,
                audited_refs if isinstance(audited_refs, list) else None,
                audit_model=audit_model,
                audit_status=audit_status,
            )
        else:
            raise ValueError(f"Unsupported merge policy: {merge_policy}")

        if merged_refs != statement_copy.get("references"):
            stats["statements_changed"] += 1
        stats["citation_extras_appended"] += len(citation_extras)
        statement_copy["references"] = merged_refs
        if annotate_merge and merge_metadata is not None:
            statement_copy["reference_merge"] = merge_metadata
        merged_response.append(statement_copy)

    part_payload["response"] = merged_response
    output_part_file.write_text(
        json.dumps(part_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge reference audit outputs into LLM part JSON files. "
            "Audited references replace the original references, with optional citation-bearing extras appended."
        )
    )
    parser.add_argument(
        "input_paths",
        nargs="+",
        type=Path,
        help="Processed-output roots, model dirs, or part JSON files.",
    )
    parser.add_argument(
        "--source-model",
        default="GLM-5",
        help="Source LLM model directory to read from.",
    )
    parser.add_argument(
        "--audit-model",
        default="reference-audit-GLM-5",
        help="Audit model directory under llm_output containing *.reference_audit.json files.",
    )
    parser.add_argument(
        "--output-model",
        default="GLM-5-reference-audit-merged",
        help="Output model directory name written under llm_output/.",
    )
    parser.add_argument(
        "--merge-policy",
        choices=("audit_authoritative", "glm_validate_internal"),
        default="audit_authoritative",
        help="How to merge source refs and audit refs.",
    )
    parser.add_argument(
        "--no-citation-extras",
        action="store_true",
        help="Do not append citation-bearing original references that are missing from the audit.",
    )
    parser.add_argument(
        "--no-annotate-merge",
        action="store_true",
        help="Do not add statement-level reference_merge metadata.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_files = collect_source_part_files(args.input_paths, args.source_model)
    stats = MergeStats(parts_found=len(source_files))

    for source_part_file in source_files:
        audit_path = llm_output_path_for_reference_audit(
            source_part_file, args.audit_model
        )
        if not audit_path.exists():
            stats.parts_missing_audit += 1
            continue

        part_stats = merge_part_file(
            source_part_file,
            audit_model=args.audit_model,
            output_model=args.output_model,
            merge_policy=args.merge_policy,
            include_citation_extras=not args.no_citation_extras,
            annotate_merge=not args.no_annotate_merge,
        )
        stats.parts_written += 1
        stats.statements_total += part_stats["statements_total"]
        stats.statements_audited += part_stats["statements_audited"]
        stats.statements_without_audit += part_stats["statements_without_audit"]
        stats.statements_changed += part_stats["statements_changed"]
        stats.citation_extras_appended += part_stats["citation_extras_appended"]

    print(
        json.dumps(
            {
                "parts_found": stats.parts_found,
                "parts_written": stats.parts_written,
                "parts_missing_audit": stats.parts_missing_audit,
                "statements_total": stats.statements_total,
                "statements_audited": stats.statements_audited,
                "statements_without_audit": stats.statements_without_audit,
                "statements_changed": stats.statements_changed,
                "citation_extras_appended": stats.citation_extras_appended,
                "merge_policy": args.merge_policy,
                "output_model": args.output_model,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
