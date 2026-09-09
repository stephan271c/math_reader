"""Read verifier input artifacts and normalize their boundary payloads.

Gold files must be mappings with ``statements`` and optional ``ref_objects``.
LLM part files must expose a ``response`` list of objects with ``statement`` and
``type``; invalid items are skipped as warnings, but invalid files are parse
errors because they make the model output set ambiguous.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from doc_processing.latex_utils.statements.normalization import normalize_statement_text

from ...llm_artifacts.discovery import iter_llm_part_json_files

from .types import (
    Candidate,
    CandidatePosition,
    GoldPaper,
    GoldStatement,
    ParseIssue,
    VerifierInputError,
    ParseWarning,
    ResolvedReferenceIndex,
    canonicalize_type,
    tokenize_norm,
)

PART_NUMBER_RE = re.compile(r"_part_(\d+)\.json$")


def get_part_number(path: Path) -> int:
    match = PART_NUMBER_RE.search(path.name)
    return int(match.group(1)) if match else 10**9


def iter_llm_json_files(llm_output_dir: Path) -> Iterable[Path]:
    return sorted(
        iter_llm_part_json_files(llm_output_dir),
        key=lambda path: (get_part_number(path), path.name),
    )


def find_statements_file(paper_id: str, data_dir: Path) -> Path | None:
    direct = data_dir / paper_id / "statements.json"
    if direct.exists():
        return direct
    matches = list(data_dir.rglob(f"{paper_id}/statements.json"))
    return matches[0] if matches else None


def find_all_statements_files(data_dir: Path) -> list[Path]:
    return sorted(path for path in data_dir.rglob("statements.json") if path.is_file())


def _normalized_statement_fields(
    raw_statement: str, raw_type: Any
) -> tuple[str, str, frozenset[str], int]:
    statement_type = canonicalize_type(raw_type)
    statement_norm = normalize_statement_text(raw_statement)
    tokens = tokenize_norm(statement_norm)
    return statement_type, statement_norm, tokens, len(statement_norm)


def _gold_schema_error(path: Path, message: str) -> VerifierInputError:
    return VerifierInputError(
        [
            {
                "file": str(path),
                "error": f"invalid_gold_statement_schema: {message}",
            }
        ]
    )


def _load_optional_mapping_list(
    owner: Mapping[str, Any],
    field_name: str,
    *,
    field_path: str,
    path: Path,
) -> tuple[dict[str, Any], ...]:
    if field_name not in owner:
        return ()

    raw_value = owner[field_name]
    if not isinstance(raw_value, list):
        raise _gold_schema_error(path, f"{field_path} must be a list when present")

    loaded: list[dict[str, Any]] = []
    for item_index, item in enumerate(raw_value):
        if not isinstance(item, Mapping):
            raise _gold_schema_error(
                path, f"{field_path}[{item_index}] must be a mapping"
            )
        loaded.append(dict(item))
    return tuple(loaded)


def load_gold_paper(path: Path) -> GoldPaper:
    """Validate the gold statement payload before matching or reference checks."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise _gold_schema_error(path, "top-level payload must be a mapping")
    if "statements" not in data:
        raise _gold_schema_error(path, "missing top-level statements field")

    raw_statements = data["statements"]
    if not isinstance(raw_statements, list):
        raise _gold_schema_error(path, "statements must be a list")

    statements: list[GoldStatement] = []

    for idx, item in enumerate(raw_statements, start=1):
        if not isinstance(item, Mapping):
            raise _gold_schema_error(path, f"statements[{idx}] must be a mapping")
        statement_text = item.get("statement")
        if not isinstance(statement_text, str) or not statement_text.strip():
            raise VerifierInputError(
                [
                    {
                        "file": str(path),
                        "error": f"invalid_gold_statement_schema: item {idx} is missing a non-empty 'statement' field",
                    }
                ]
            )
        raw = statement_text
        statement_type, norm, tokens, normalized_char_count = (
            _normalized_statement_fields(raw, item.get("type", ""))
        )
        raw_statement_type = str(item.get("type", "") or "")
        references = _load_optional_mapping_list(
            item,
            "references",
            field_path=f"statements[{idx}].references",
            path=path,
        )
        statements.append(
            GoldStatement(
                index=idx,
                statement_type=statement_type,
                content_raw=raw,
                content_norm=norm,
                tokens=tokens,
                normalized_char_count=normalized_char_count,
                label=item.get("label"),
                line_number=item.get("line_number"),
                raw_statement_type=raw_statement_type,
                references=references,
            )
        )

    ref_objects = _load_optional_mapping_list(
        data,
        "ref_objects",
        field_path="ref_objects",
        path=path,
    )

    return GoldPaper(statements=tuple(statements), ref_objects=ref_objects)


def load_gold_statements(path: Path) -> list[GoldStatement]:
    return list(load_gold_paper(path).statements)


def _warning_for_item(item: object) -> tuple[str, bool]:
    if not isinstance(item, dict):
        return "non_dict_item", False

    statement = item.get("statement")
    statement_type = item.get("type")
    valid_statement = isinstance(statement, str)
    valid_type = isinstance(statement_type, str)

    if valid_statement and valid_type:
        return "", True
    if not valid_statement and not valid_type:
        return "missing_statement_and_type", False
    if not valid_statement:
        return "missing_statement", False
    return "missing_type", False


def load_candidates(
    llm_output_dirs: list[Path],
) -> tuple[list[Candidate], list[ParseIssue], int, list[ParseWarning]]:
    """Load candidate statements in deterministic part/index order.

    Returns ``(candidates, parse_errors, file_count, parse_warnings)``. Candidate
    ``global_index`` values are assigned after sorting and are the report-local
    identity used by matching and resolved-reference analysis.
    """
    parse_errors: list[ParseIssue] = []
    parse_warnings: list[ParseWarning] = []
    candidates: list[Candidate] = []
    file_count = 0

    for llm_output_dir in llm_output_dirs:
        for json_path in iter_llm_json_files(llm_output_dir):
            file_count += 1
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                parse_errors.append(
                    ParseIssue(file=str(json_path), error=f"invalid_json: {exc}")
                )
                continue

            response = payload.get("response")
            if not isinstance(response, list):
                parse_errors.append(
                    ParseIssue(file=str(json_path), error="response_not_list")
                )
                continue

            part_number = get_part_number(json_path)
            for idx, item in enumerate(response):
                warning_code, is_valid = _warning_for_item(item)
                if not is_valid:
                    parse_warnings.append(
                        ParseWarning(
                            file=str(json_path),
                            warning=warning_code,
                            index_in_response=idx,
                        )
                    )
                    continue

                statement = item["statement"]
                statement_type = item["type"]
                canonical_type, norm, tokens, normalized_char_count = (
                    _normalized_statement_fields(statement, statement_type)
                )
                candidates.append(
                    Candidate(
                        global_index=0,
                        statement_type=canonical_type,
                        statement_raw=statement,
                        statement_norm=norm,
                        tokens=tokens,
                        normalized_char_count=normalized_char_count,
                        part_file=json_path.name,
                        part_number=part_number,
                        index_in_part=idx,
                        raw_statement_type=statement_type,
                    )
                )

    sorted_candidates = sorted(
        candidates, key=lambda c: (c.part_number, c.part_file, c.index_in_part)
    )
    candidates_with_index = [
        replace(candidate, global_index=idx)
        for idx, candidate in enumerate(sorted_candidates)
    ]

    return candidates_with_index, parse_errors, file_count, parse_warnings


def candidates_to_gold_statements(candidates: list[Candidate]) -> list[GoldStatement]:
    """Convert Candidate objects into GoldStatement objects.

    This lets one LLM's extracted statements serve as the "reference" set
    when comparing two LLMs against each other.
    """
    return [
        GoldStatement(
            index=i + 1,
            statement_type=c.statement_type,
            content_raw=c.statement_raw,
            content_norm=c.statement_norm,
            tokens=c.tokens,
            normalized_char_count=c.normalized_char_count,
            label=None,
            line_number=None,
            raw_statement_type=c.raw_statement_type,
        )
        for i, c in enumerate(candidates)
    ]


def load_resolved_reference_data(
    llm_output_dirs: list[Path],
    candidates: list[Candidate],
    resolved_report_name: str,
) -> tuple[ResolvedReferenceIndex | None, str | None]:
    """Load resolved reference artifacts beside one candidate input root.

    Returns ``(data, reason)`` where ``data`` is ``None`` when unavailable.
    Reference analysis intentionally accepts one input root so resolved
    statement indices cannot collide across separately loaded roots.
    """
    if len(llm_output_dirs) != 1:
        return None, "reference_analysis_requires_single_model_directory"

    model_dir = llm_output_dirs[0]
    resolved_path = model_dir / resolved_report_name
    if not resolved_path.exists():
        return None, f"missing_resolved_report:{resolved_path.name}"

    try:
        payload = json.loads(resolved_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, f"invalid_resolved_report_json:{exc}"

    statements = payload.get("statements")
    if not isinstance(statements, list):
        return None, "invalid_resolved_report_schema:statements_not_list"

    return (
        build_resolved_reference_data(
            statements=statements,
            candidates=candidates,
            report_path=resolved_path,
        ),
        None,
    )


def build_resolved_reference_data(
    *,
    statements: list[Any],
    candidates: list[Candidate],
    report_path: Path,
) -> ResolvedReferenceIndex:
    """Build lookup maps from resolved statements to verifier candidates.

    The resolved report is matched to candidates by ``part_file`` and
    ``part_statement_index`` rather than by text so reference checks keep the
    same identity as the statement verifier.
    """
    position_to_candidate_global: dict[CandidatePosition, int] = {
        CandidatePosition(
            part_file=candidate.part_file,
            index_in_part=candidate.index_in_part,
        ): candidate.global_index
        for candidate in candidates
    }

    candidate_global_to_statement: dict[int, dict[str, Any]] = {}
    global_index_by_resolved: dict[int, int] = {}
    part_position_to_statement: dict[CandidatePosition, dict[str, Any]] = {}

    for statement in statements:
        if not isinstance(statement, dict):
            continue
        part_file = statement.get("part_file")
        part_index = statement.get("part_statement_index")
        if not isinstance(part_file, str) or not isinstance(part_index, int):
            continue

        part_position = CandidatePosition(
            part_file=part_file,
            index_in_part=part_index,
        )
        part_position_to_statement[part_position] = statement

        candidate_global = position_to_candidate_global.get(part_position)
        if (
            candidate_global is not None
            and candidate_global not in candidate_global_to_statement
        ):
            candidate_global_to_statement[candidate_global] = statement

        resolved_index = statement.get("index")
        if isinstance(resolved_index, int) and candidate_global is not None:
            global_index_by_resolved[resolved_index] = candidate_global

    return ResolvedReferenceIndex(
        report_path=report_path,
        candidate_global_to_statement=candidate_global_to_statement,
        global_index_by_resolved=global_index_by_resolved,
        part_position_to_statement=part_position_to_statement,
    )
