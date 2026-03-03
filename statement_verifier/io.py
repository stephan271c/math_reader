from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from .normalize import RE, normalize_statement_text
from .types import (
    Candidate,
    GoldStatement,
    ParseIssue,
    ParseWarning,
    canonicalize_type,
    tokenize_norm,
)


def get_part_number(path: Path) -> int:
    match = RE["part_number"].search(path.name)
    return int(match.group(1)) if match else 10**9


def iter_llm_json_files(llm_output_dir: Path) -> Iterable[Path]:
    return sorted(
        (
            path
            for path in llm_output_dir.glob("*.json")
            if not path.name.startswith("verification_report")
        ),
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


def find_llm_output_dirs(paper_id: str, processed_dir: Path) -> list[Path]:
    return sorted(
        {
            path
            for pattern in (
                f"{paper_id}/{paper_id}/{paper_id}/llm_output",
                f"*/{paper_id}/{paper_id}/{paper_id}/llm_output",
            )
            for path in processed_dir.glob(pattern)
            if path.is_dir()
        }
    )


def load_gold_statements(path: Path) -> list[GoldStatement]:
    data = json.loads(path.read_text(encoding="utf-8"))
    statements: list[GoldStatement] = []

    for idx, item in enumerate(data.get("statements", []), start=1):
        # New schema supports separating proof from statement text.
        # Fall back to legacy `content` when `statement` is unavailable.
        statement_text = item.get("statement")
        if not isinstance(statement_text, str) or not statement_text.strip():
            statement_text = item.get("content", "")
        raw = str(statement_text or "")
        norm = normalize_statement_text(raw)
        statements.append(
            GoldStatement(
                index=idx,
                statement_type=canonicalize_type(item.get("type", "")),
                content_raw=raw,
                content_norm=norm,
                tokens=tokenize_norm(norm),
                norm_len=len(norm),
                label=item.get("label"),
                line_number=item.get("line_number"),
            )
        )

    return statements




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
                parse_errors.append(ParseIssue(file=str(json_path), error=f"invalid_json: {exc}"))
                continue

            response = payload.get("response")
            if not isinstance(response, list):
                parse_errors.append(ParseIssue(file=str(json_path), error="response_not_list"))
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
                norm = normalize_statement_text(statement)
                candidates.append(
                    Candidate(
                        global_index=0,
                        statement_type=canonicalize_type(statement_type),
                        statement_raw=statement,
                        statement_norm=norm,
                        tokens=tokenize_norm(norm),
                        norm_len=len(norm),
                        part_file=json_path.name,
                        part_number=part_number,
                        index_in_part=idx,
                    )
                )

    sorted_candidates = sorted(candidates, key=lambda c: (c.part_number, c.part_file, c.index_in_part))
    candidates_with_index = [replace(candidate, global_index=idx) for idx, candidate in enumerate(sorted_candidates)]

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


def find_llm_subdir(paper_id: str, processed_dir: Path, llm_name: str) -> Path | None:
    """Locate a specific LLM's output directory for a paper.

    Searches patterns like ``<processed_dir>/*/<paper>/<paper>/<paper>/llm_output/<llm_name>``
    and returns the first matching directory, or ``None`` if not found.
    """
    for pattern in (
        f"{paper_id}/{paper_id}/{paper_id}/llm_output/{llm_name}",
        f"*/{paper_id}/{paper_id}/{paper_id}/llm_output/{llm_name}",
    ):
        matches = sorted(p for p in processed_dir.glob(pattern) if p.is_dir())
        if matches:
            return matches[0]
    return None
