from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.llm_io.discovery import iter_llm_part_json_files

from .types import (
    Candidate,
    GoldPaper,
    GoldStatement,
    ParseIssue,
    ParseabilityError,
    ParseWarning,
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


def load_gold_paper(path: Path) -> GoldPaper:
    data = json.loads(path.read_text(encoding="utf-8"))
    statements: list[GoldStatement] = []

    for idx, item in enumerate(data.get("statements", []), start=1):
        statement_text = item.get("statement")
        if not isinstance(statement_text, str) or not statement_text.strip():
            raise ParseabilityError(
                [
                    {
                        "file": str(path),
                        "error": f"invalid_gold_statement_schema: item {idx} is missing a non-empty 'statement' field",
                    }
                ]
            )
        raw = statement_text
        statement_type, norm, tokens, norm_len = _normalized_statement_fields(
            raw, item.get("type", "")
        )
        raw_references = item.get("references")
        references: tuple[dict[str, Any], ...] = ()
        if isinstance(raw_references, list):
            references = tuple(
                dict(ref) for ref in raw_references if isinstance(ref, dict)
            )
        statements.append(
            GoldStatement(
                index=idx,
                statement_type=statement_type,
                content_raw=raw,
                content_norm=norm,
                tokens=tokens,
                norm_len=norm_len,
                label=item.get("label"),
                line_number=item.get("line_number"),
                references=references,
            )
        )

    ref_objects: tuple[dict[str, Any], ...] = ()
    raw_ref_objects = data.get("ref_objects")
    if isinstance(raw_ref_objects, list):
        ref_objects = tuple(
            dict(ref_object)
            for ref_object in raw_ref_objects
            if isinstance(ref_object, dict)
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
    """Load and sort all candidates.

    Returns `(candidates, parse_errors, file_count, parse_warnings)`.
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
                canonical_type, norm, tokens, norm_len = _normalized_statement_fields(
                    statement, statement_type
                )
                candidates.append(
                    Candidate(
                        global_index=0,
                        statement_type=canonical_type,
                        statement_raw=statement,
                        statement_norm=norm,
                        tokens=tokens,
                        norm_len=norm_len,
                        part_file=json_path.name,
                        part_number=part_number,
                        index_in_part=idx,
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
            norm_len=c.norm_len,
            label=None,
            line_number=None,
        )
        for i, c in enumerate(candidates)
    ]


def load_resolved_reference_data(
    llm_output_dirs: list[Path],
    candidates: list[Candidate],
    resolved_report_name: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load resolved reference artifacts for one model directory.

    Returns ``(data, reason)`` where ``data`` is ``None`` when unavailable and
    ``reason`` describes why.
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

    tuple_to_candidate_global: dict[tuple[str, int], int] = {
        (candidate.part_file, candidate.index_in_part): candidate.global_index
        for candidate in candidates
    }

    candidate_global_to_statement: dict[int, dict[str, Any]] = {}
    resolved_index_to_candidate_global: dict[int, int] = {}
    part_tuple_to_statement: dict[tuple[str, int], dict[str, Any]] = {}

    for statement in statements:
        if not isinstance(statement, dict):
            continue
        part_file = statement.get("part_file")
        part_index = statement.get("part_statement_index")
        if not isinstance(part_file, str) or not isinstance(part_index, int):
            continue

        part_key = (part_file, part_index)
        part_tuple_to_statement[part_key] = statement

        candidate_global = tuple_to_candidate_global.get(part_key)
        if (
            candidate_global is not None
            and candidate_global not in candidate_global_to_statement
        ):
            candidate_global_to_statement[candidate_global] = statement

        resolved_index = statement.get("index")
        if isinstance(resolved_index, int) and candidate_global is not None:
            resolved_index_to_candidate_global[resolved_index] = candidate_global

    return (
        {
            "report_path": str(resolved_path),
            "candidate_global_to_statement": candidate_global_to_statement,
            "resolved_index_to_candidate_global": resolved_index_to_candidate_global,
            "part_tuple_to_statement": part_tuple_to_statement,
        },
        None,
    )
