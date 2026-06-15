"""Audit statement reference objects with LiteLLM against an OpenAI-compatible API.

This script reads normalized statement extraction payloads from
``llm_output/<source-model>/*_part_*.json``, sends one request per statement or
per statement batch, and writes one aggregate audit report per source part into
a sibling model directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs
from doc_processing.llm_io.litellm_client import send_llm_request
from doc_processing.llm_io.payloads import extract_response_text, normalize_llm_payload

from ..llm_artifacts.model_paths import (
    extract_paper_id_from_part,
    llm_output_path_for_reference_audit,
    sanitize_model_name,
)
from .runner_helpers import (
    collect_source_part_files,
    configure_cli_logging,
    find_source_part_files,  # noqa: F401 - re-exported for existing imports
    log_llm_result_summary,
    partition_existing_outputs,
    print_dry_run_report,
    setup_runner_signal_handlers,
    validate_input_paths,
)
from .shutdown import is_shutdown_requested

DEFAULT_MODEL = "GLM-5"
DEFAULT_SOURCE_MODEL = "GLM-5"  # where to read the parts jsons
DEFAULT_PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "extract_refs.md"
DEFAULT_DELAY_SECONDS = 15.0
DEFAULT_DELAY_AFTER_REQUEST = 5.0
DEFAULT_CONCURRENCY = 1
DEFAULT_BATCH_CHAR_LIMIT = 20000

logger = logging.getLogger(__name__)

BATCH_PROMPT_SUFFIX = """

If the user message is a JSON object with a "statements" array, treat it as a batched request.
Return a JSON array with exactly one object per input statement, in the same order.
Each output object must contain:
- "statement_index": copy the input statement_index exactly.
- "references": an array of reference objects using the same schema you normally return for a single statement. Use [] when no references are found.
- "equations": an array of equation tag strings using the same schema you normally return for a single statement. Use [] when no equation tags are found.
Do not omit statements. Do not wrap the response in markdown fences.
"""


@dataclass(slots=True)
class StatementJob:
    source_part_path: Path
    output_path: Path
    part_file: str
    paper_id: str
    statement_index: int
    statement_name: str
    statement_type: str
    author_label: str | None
    system_number: str | None
    request_payload: dict[str, Any]


@dataclass(slots=True)
class StatementBatchJob:
    source_part_path: Path
    output_path: Path
    part_file: str
    paper_id: str
    statement_jobs: list[StatementJob]
    request_payload: dict[str, Any]
    request_char_count: int
    batched_request: bool

    @property
    def batch_size(self) -> int:
        return len(self.statement_jobs)


@dataclass(slots=True)
class PartAuditState:
    source_part_path: Path
    output_path: Path
    prompt_file: Path
    source_model: str
    api_model: str
    total_statements: int
    invalid_source_entries: int = 0
    results_by_index: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def attempted_statements(self) -> int:
        return len(self.results_by_index)


@dataclass(slots=True)
class RunStats:
    parts_processed: int = 0
    parts_skipped: int = 0
    parts_errors: int = 0
    parts_found: int = 0
    request_batches_total: int = 0
    statements_total: int = 0
    statements_succeeded: int = 0
    statements_failed: int = 0
    invalid_source_entries: int = 0


def normalize_optional_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def normalize_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        stripped = item.strip()
        if stripped:
            normalized.append(stripped)
    return normalized


def warning_for_statement_entry(item: object) -> tuple[str, bool]:
    if not isinstance(item, dict):
        return "non_dict_item", False

    statement = item.get("statement")
    valid_statement = isinstance(statement, str) and bool(statement.strip())
    proof = item.get("proof")
    valid_proof = isinstance(proof, str) and bool(proof.strip())

    if valid_statement or valid_proof:
        return "", True
    return "missing_statement_and_proof", False


def build_statement_name(
    statement: dict[str, Any], part_file: str, statement_index: int
) -> str:
    statement_type = normalize_optional_str(statement.get("type")) or "Statement"
    author_label = normalize_optional_str(statement.get("author_label"))
    system_number = normalize_optional_str(statement.get("system_number"))
    if author_label:
        return f"{statement_type} {author_label}"
    if system_number:
        return f"{statement_type} {system_number}"
    return f"{statement_type} {part_file}#{statement_index}"


def build_statement_request_payload(
    source_part_path: Path, statement: dict[str, Any], statement_index: int
) -> dict[str, Any]:
    part_file = source_part_path.name
    statement_type = normalize_optional_str(statement.get("type")) or "Statement"
    author_label = normalize_optional_str(statement.get("author_label"))
    system_number = normalize_optional_str(statement.get("system_number"))
    proof = statement.get("proof") if isinstance(statement.get("proof"), str) else None
    raw_references = statement.get("references")
    references = (
        [dict(ref) for ref in raw_references if isinstance(ref, dict)]
        if isinstance(raw_references, list)
        else []
    )
    equations = normalize_string_list(statement.get("equations"))

    return {
        "paper_id": extract_paper_id_from_part(source_part_path),
        "part_file": part_file,
        "statement_index": statement_index,
        "statement_name": build_statement_name(statement, part_file, statement_index),
        "type": statement_type,
        "author_label": author_label,
        "system_number": system_number,
        "statement": statement.get("statement"),
        "proof": proof,
        "equations": equations,
        "references": references,
    }


def parse_reference_response(
    source_file: str, completion: dict[str, Any]
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None, str | None]:
    try:
        normalized = normalize_llm_payload(
            {"source_file": source_file, "raw_completion": completion}
        )
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)

    response = normalized.get("response")
    if not isinstance(response, list):
        return None, normalized, "parsed_response_not_list"
    if not all(isinstance(item, dict) for item in response):
        return None, normalized, "parsed_response_contains_non_object_items"
    return [dict(item) for item in response], normalized, None


def extract_completion_metadata(
    completion: dict[str, Any],
) -> tuple[Any, str | None, int | None]:
    usage = completion.get("usage")
    if not isinstance(usage, dict):
        usage = None

    finish_reason = None
    choices = completion.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice_finish_reason = choices[0].get("finish_reason")
        if isinstance(choice_finish_reason, str):
            finish_reason = choice_finish_reason

    raw_response_text = extract_response_text(completion)
    raw_response_chars = (
        len(raw_response_text) if isinstance(raw_response_text, str) else None
    )
    return usage, finish_reason, raw_response_chars


def build_system_prompt(prompt_text: str, batch_char_limit: int | None) -> str:
    if batch_char_limit is None:
        return prompt_text
    return f"{prompt_text.rstrip()}\n{BATCH_PROMPT_SUFFIX}"


def request_payload_char_count(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def build_batch_request_payload(
    statement_jobs: list[StatementJob], batched_request: bool
) -> dict[str, Any]:
    if not statement_jobs:
        raise ValueError("statement_jobs must not be empty")
    if not batched_request:
        return dict(statement_jobs[0].request_payload)
    return {"statements": [dict(job.request_payload) for job in statement_jobs]}


def _make_statement_batch_job(
    statement_jobs: list[StatementJob], batched_request: bool
) -> StatementBatchJob:
    if not statement_jobs:
        raise ValueError("statement_jobs must not be empty")
    request_payload = build_batch_request_payload(
        statement_jobs, batched_request=batched_request
    )
    first_job = statement_jobs[0]
    return StatementBatchJob(
        source_part_path=first_job.source_part_path,
        output_path=first_job.output_path,
        part_file=first_job.part_file,
        paper_id=first_job.paper_id,
        statement_jobs=list(statement_jobs),
        request_payload=request_payload,
        request_char_count=request_payload_char_count(request_payload),
        batched_request=batched_request,
    )


def build_statement_batch_jobs(
    statement_jobs: list[StatementJob], batch_char_limit: int | None
) -> list[StatementBatchJob]:
    if batch_char_limit is not None and batch_char_limit < 1:
        raise ValueError("batch_char_limit must be a positive integer")

    if batch_char_limit is None:
        return [
            _make_statement_batch_job([job], batched_request=False)
            for job in statement_jobs
        ]

    batch_jobs: list[StatementBatchJob] = []
    current_batch: list[StatementJob] = []

    for statement_job in statement_jobs:
        if not current_batch:
            current_batch = [statement_job]
            continue

        candidate_jobs = [*current_batch, statement_job]
        candidate_payload = build_batch_request_payload(
            candidate_jobs, batched_request=True
        )
        if request_payload_char_count(candidate_payload) <= batch_char_limit:
            current_batch = candidate_jobs
            continue

        batch_jobs.append(
            _make_statement_batch_job(current_batch, batched_request=True)
        )
        current_batch = [statement_job]

    if current_batch:
        batch_jobs.append(
            _make_statement_batch_job(current_batch, batched_request=True)
        )

    return batch_jobs


def build_statement_result(
    statement_job: StatementJob,
    *,
    response: Any,
    audited_references: list[dict[str, Any]] | None,
    audited_equations: list[str] | None,
    usage: Any,
    finish_reason: str | None,
    raw_response_chars: int | None,
    error: str | None,
) -> dict[str, Any]:
    return {
        "source_part_path": str(statement_job.source_part_path),
        "statement_index": statement_job.statement_index,
        "statement_name": statement_job.statement_name,
        "type": statement_job.statement_type,
        "author_label": statement_job.author_label,
        "system_number": statement_job.system_number,
        "request": statement_job.request_payload,
        "response": response,
        "audited_references": audited_references,
        "audited_equations": audited_equations,
        "usage": usage,
        "finish_reason": finish_reason,
        "raw_response_chars": raw_response_chars,
        "error": error,
    }


def _extract_references_from_batched_item(
    item: dict[str, Any],
) -> tuple[list[dict[str, Any]] | None, str | None]:
    references = item.get("references")
    if references is None:
        return [], None
    if not isinstance(references, list):
        return None, "batched_response_references_not_list"
    if not all(isinstance(ref, dict) for ref in references):
        return None, "batched_response_references_contains_non_object_items"
    return [dict(ref) for ref in references], None


def _extract_equations_from_batched_item(
    item: dict[str, Any],
) -> tuple[list[str] | None, str | None]:
    equations = item.get("equations")
    if equations is None:
        return [], None
    if not isinstance(equations, list):
        return None, "batched_response_equations_not_list"
    if not all(isinstance(equation, str) for equation in equations):
        return None, "batched_response_equations_contains_non_string_items"
    return normalize_string_list(equations), None


def extract_audited_fields_from_item(
    item: dict[str, Any],
    *,
    context: str,
) -> tuple[list[dict[str, Any]] | None, list[str] | None, str | None]:
    references = item.get("references")
    if references is None:
        normalized_references: list[dict[str, Any]] = []
    elif isinstance(references, list) and all(
        isinstance(ref, dict) for ref in references
    ):
        normalized_references = [dict(ref) for ref in references]
    elif context == "batched_item":
        return None, None, "batched_response_references_not_list"
    else:
        return None, None, "response_references_not_list"

    equations = item.get("equations")
    if equations is None:
        normalized_equations: list[str] = []
    elif isinstance(equations, list) and all(
        isinstance(equation, str) for equation in equations
    ):
        normalized_equations = normalize_string_list(equations)
    elif context == "batched_item":
        return None, None, "batched_response_equations_not_list"
    else:
        return None, None, "response_equations_not_list"

    return normalized_references, normalized_equations, None


def extract_audited_fields_from_response_items(
    response_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]] | None, list[str] | None, str | None]:
    audited_references: list[dict[str, Any]] = []
    audited_equations: list[str] = []

    for item in response_items:
        references, equations, error = extract_audited_fields_from_item(
            item, context="response_item"
        )
        if error is not None:
            return None, None, error
        audited_references.extend(references or [])
        audited_equations.extend(equations or [])

    return audited_references, audited_equations, None


def parse_batched_statement_results(
    batch_job: StatementBatchJob,
    parsed_response: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]] | None, str | None]:
    expected_indices = [
        statement_job.statement_index for statement_job in batch_job.statement_jobs
    ]
    expected_index_set = set(expected_indices)

    if len(parsed_response) != len(batch_job.statement_jobs):
        return None, "batched_response_length_mismatch"

    if all(isinstance(item.get("statement_index"), int) for item in parsed_response):
        parsed_by_index: dict[int, dict[str, Any]] = {}
        for item in parsed_response:
            statement_index = item["statement_index"]
            references, error = _extract_references_from_batched_item(item)
            if error is not None:
                return None, error
            equations, error = _extract_equations_from_batched_item(item)
            if error is not None:
                return None, error
            parsed_by_index[statement_index] = {
                "statement_index": statement_index,
                "references": references or [],
                "equations": equations or [],
            }
        if set(parsed_by_index) != expected_index_set:
            return None, "batched_response_statement_indices_mismatch"
        return parsed_by_index, None

    parsed_by_index = {}
    for statement_job, item in zip(
        batch_job.statement_jobs, parsed_response, strict=True
    ):
        references, error = _extract_references_from_batched_item(item)
        if error is not None:
            return None, error
        equations, error = _extract_equations_from_batched_item(item)
        if error is not None:
            return None, error
        parsed_by_index[statement_job.statement_index] = {
            "statement_index": statement_job.statement_index,
            "references": references or [],
            "equations": equations or [],
        }
    return parsed_by_index, None


def _build_part_jobs(
    part_file: Path,
    output_model: str,
    prompt_file: Path,
    source_model: str,
    api_model: str,
) -> tuple[PartAuditState | None, list[StatementJob], str | None]:
    try:
        payload = json.loads(part_file.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, [], f"invalid_json: {exc}"

    response = payload.get("response")
    if not isinstance(response, list):
        return None, [], "response_not_list"

    output_path = llm_output_path_for_reference_audit(part_file, output_model)
    state = PartAuditState(
        source_part_path=part_file,
        output_path=output_path,
        prompt_file=prompt_file,
        source_model=source_model,
        api_model=api_model,
        total_statements=len(response),
    )

    jobs: list[StatementJob] = []
    for statement_index, item in enumerate(response):
        warning_code, is_valid = warning_for_statement_entry(item)
        if not is_valid:
            state.invalid_source_entries += 1
            logger.warning(
                "Skipping invalid statement entry %s[%d]: %s",
                part_file.name,
                statement_index,
                warning_code,
            )
            continue

        statement = dict(item)
        request_payload = build_statement_request_payload(
            part_file, statement, statement_index
        )
        jobs.append(
            StatementJob(
                source_part_path=part_file,
                output_path=output_path,
                part_file=part_file.name,
                paper_id=extract_paper_id_from_part(part_file),
                statement_index=statement_index,
                statement_name=request_payload["statement_name"],
                statement_type=request_payload["type"],
                author_label=request_payload["author_label"],
                system_number=request_payload["system_number"],
                request_payload=request_payload,
            )
        )

    return state, jobs, None


async def _process_statement_batch_job_body(
    client,
    batch_job: StatementBatchJob,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
) -> list[dict[str, Any]]:
    statement_indices = [
        statement_job.statement_index for statement_job in batch_job.statement_jobs
    ]
    logger.info(
        "[%d/%d] Processing: %s statements=%s batch_size=%d chars=%d",
        idx,
        total,
        batch_job.part_file,
        statement_indices,
        batch_job.batch_size,
        batch_job.request_char_count,
    )
    content = json.dumps(batch_job.request_payload, indent=2, ensure_ascii=False)

    start_time = time.monotonic()
    completion = await send_llm_request(
        client,
        content,
        system_prompt,
        model,
    )
    parsed_response, normalized, parse_error = parse_reference_response(
        str(batch_job.source_part_path),
        completion,
    )
    elapsed = time.monotonic() - start_time
    fallback_usage, fallback_finish_reason, fallback_raw_response_chars = (
        extract_completion_metadata(completion)
    )
    usage = normalized.get("usage") if isinstance(normalized, dict) else fallback_usage
    finish_reason = (
        normalized.get("finish_reason")
        if isinstance(normalized, dict)
        else fallback_finish_reason
    )
    raw_response_chars = (
        normalized.get("raw_response_chars")
        if isinstance(normalized, dict)
        else fallback_raw_response_chars
    )

    token_info = ""
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens", "?")
        completion_tokens = usage.get("completion_tokens", "?")
        token_info = f" (prompt: {prompt_tokens}, completion: {completion_tokens}, {elapsed:.1f}s)"
    else:
        token_info = f" ({elapsed:.1f}s)"

    batched_results: dict[int, dict[str, Any]] | None = None
    if parse_error is None and batch_job.batched_request:
        assert parsed_response is not None
        batched_results, parse_error = parse_batched_statement_results(
            batch_job, parsed_response
        )

    if parse_error is None:
        logger.info(
            "  -> Parsed: %s statements=%s%s",
            batch_job.part_file,
            statement_indices,
            token_info,
        )
    else:
        logger.warning(
            "  -> Parse error: %s statements=%s: %s%s",
            batch_job.part_file,
            statement_indices,
            parse_error,
            token_info,
        )

    if parse_error is not None:
        return [
            build_statement_result(
                statement_job,
                response=None,
                audited_references=None,
                audited_equations=None,
                usage=usage,
                finish_reason=finish_reason,
                raw_response_chars=raw_response_chars
                if isinstance(raw_response_chars, int)
                else None,
                error=parse_error,
            )
            for statement_job in batch_job.statement_jobs
        ]

    if batch_job.batched_request:
        assert batched_results is not None
        return [
            build_statement_result(
                statement_job,
                response=batched_results.get(statement_job.statement_index),
                audited_references=(
                    batched_results.get(statement_job.statement_index) or {}
                ).get("references"),
                audited_equations=(
                    batched_results.get(statement_job.statement_index) or {}
                ).get("equations"),
                usage=usage,
                finish_reason=finish_reason,
                raw_response_chars=raw_response_chars
                if isinstance(raw_response_chars, int)
                else None,
                error=None,
            )
            for statement_job in batch_job.statement_jobs
        ]

    assert parsed_response is not None
    audited_references, audited_equations, audit_error = (
        extract_audited_fields_from_response_items(parsed_response)
    )
    return [
        build_statement_result(
            batch_job.statement_jobs[0],
            response=parsed_response,
            audited_references=audited_references,
            audited_equations=audited_equations,
            usage=usage,
            finish_reason=finish_reason,
            raw_response_chars=raw_response_chars
            if isinstance(raw_response_chars, int)
            else None,
            error=audit_error,
        )
    ]


def _batch_error_results(
    batch_job: StatementBatchJob, error: str
) -> list[dict[str, Any]]:
    return [
        build_statement_result(
            statement_job,
            response=None,
            audited_references=None,
            audited_equations=None,
            usage=None,
            finish_reason=None,
            raw_response_chars=None,
            error=error,
        )
        for statement_job in batch_job.statement_jobs
    ]


def _validate_statement_batch_results(
    batch_job: StatementBatchJob,
    batch_results: Any,
    states: dict[Path, PartAuditState],
) -> list[tuple[Path, int, dict[str, Any]]]:
    if not isinstance(batch_results, list):
        raise TypeError(
            f"Statement batch job for {batch_job.source_part_path} returned "
            f"{type(batch_results).__name__}, expected list[dict] "
            f"(batch_size={batch_job.batch_size})"
        )

    expected_pairs = {
        (statement_job.source_part_path, statement_job.statement_index)
        for statement_job in batch_job.statement_jobs
    }
    seen_pairs: set[tuple[Path, int]] = set()
    validated: list[tuple[Path, int, dict[str, Any]]] = []
    for statement_result in batch_results:
        if not isinstance(statement_result, dict):
            raise TypeError(
                f"Statement batch job for {batch_job.source_part_path} returned "
                f"{type(statement_result).__name__} item, expected dict"
            )
        if "source_part_path" not in statement_result:
            raise KeyError(
                "Statement batch result missing source_part_path for scheduled "
                f"batch {batch_job.source_part_path}"
            )
        if "statement_index" not in statement_result:
            raise KeyError(
                "Statement batch result missing statement_index for scheduled "
                f"batch {batch_job.source_part_path}"
            )

        try:
            part_path = Path(statement_result["source_part_path"])
        except TypeError as exc:
            raise TypeError(
                "Statement batch result source_part_path must be path-like for "
                f"scheduled batch {batch_job.source_part_path}"
            ) from exc
        statement_index = statement_result["statement_index"]
        if not isinstance(statement_index, int) or isinstance(statement_index, bool):
            raise TypeError(
                "Statement batch result statement_index must be a non-bool int "
                "for scheduled "
                f"batch {batch_job.source_part_path}"
            )
        if part_path not in states:
            raise RuntimeError(
                "Statement batch result routed to unknown source part "
                f"{part_path}; scheduled batch source was {batch_job.source_part_path}"
            )
        result_pair = (part_path, statement_index)
        if result_pair not in expected_pairs:
            raise RuntimeError(
                "Statement batch result was not scheduled for this batch: "
                f"{part_path}#{statement_index}; scheduled batch source was "
                f"{batch_job.source_part_path}"
            )
        if result_pair in seen_pairs:
            raise RuntimeError(
                "Statement batch result duplicated scheduled statement: "
                f"{part_path}#{statement_index}; scheduled batch source was "
                f"{batch_job.source_part_path}"
            )
        seen_pairs.add(result_pair)
        validated.append((part_path, statement_index, statement_result))

    missing_pairs = expected_pairs - seen_pairs
    if missing_pairs:
        formatted_missing = ", ".join(
            f"{part_path}#{statement_index}"
            for part_path, statement_index in sorted(
                missing_pairs, key=lambda pair: (str(pair[0]), pair[1])
            )
        )
        raise RuntimeError(
            "Statement batch result missing scheduled statements for "
            f"{batch_job.source_part_path}: {formatted_missing}"
        )
    return validated


def write_part_audit(state: PartAuditState) -> tuple[int, int]:
    ordered_results = [
        state.results_by_index[idx] for idx in sorted(state.results_by_index)
    ]
    success_count = sum(1 for result in ordered_results if result.get("error") is None)
    error_count = len(ordered_results) - success_count

    output_data = {
        "source_part_file": str(state.source_part_path),
        "source_model": state.source_model,
        "api_model": state.api_model,
        "prompt_file": str(state.prompt_file),
        "total_statements": state.total_statements,
        "attempted_statements": len(ordered_results),
        "success_count": success_count,
        "error_count": error_count,
        "invalid_source_entries": state.invalid_source_entries,
        "results": ordered_results,
    }
    state.output_path.parent.mkdir(parents=True, exist_ok=True)
    state.output_path.write_text(
        json.dumps(output_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return success_count, error_count


async def process_files_async(
    input_paths: list[Path],
    prompt_file: Path,
    model: str,
    source_model: str = DEFAULT_SOURCE_MODEL,
    output_model: str | None = None,
    delay: float = DEFAULT_DELAY_SECONDS,
    delay_after_request: float = DEFAULT_DELAY_AFTER_REQUEST,
    concurrency: int = DEFAULT_CONCURRENCY,
    batch_char_limit: int | None = DEFAULT_BATCH_CHAR_LIMIT,
    dry_run: bool = False,
    skip_existing: bool = True,
) -> RunStats:
    prompt_text = load_prompt_file(prompt_file)
    system_prompt = build_system_prompt(prompt_text, batch_char_limit=batch_char_limit)

    selected_output_model = (
        output_model or f"reference-audit-{sanitize_model_name(model)}"
    )
    logger.info("Using prompt from: %s (%d chars)", prompt_file, len(system_prompt))
    logger.info("Source model: %s", source_model)
    logger.info("Output model directory: %s", selected_output_model)
    if batch_char_limit is not None:
        logger.info("Batch character limit: %d", batch_char_limit)

    part_files = collect_source_part_files(input_paths, source_model)
    stats = RunStats(parts_found=len(part_files))

    if not part_files:
        joined_paths = ", ".join(str(path) for path in input_paths)
        logger.error("No source part JSON files found under: %s", joined_paths)
        return stats

    logger.info("Found %d source part files to check", len(part_files))

    part_output_jobs, stats.parts_skipped = partition_existing_outputs(
        part_files,
        lambda part_file: llm_output_path_for_reference_audit(
            part_file, selected_output_model
        ),
        skip_existing=skip_existing,
        logger=logger,
        skip_log_message="Skipping (audit exists): %s",
    )
    parts_to_process = [part_file for _, part_file, _ in part_output_jobs]

    logger.info(
        "Parts to process: %d (skipping %d existing)",
        len(parts_to_process),
        stats.parts_skipped,
    )

    states: dict[Path, PartAuditState] = {}
    batch_jobs: list[StatementBatchJob] = []
    for part_file in parts_to_process:
        state, part_jobs, error = _build_part_jobs(
            part_file=part_file,
            output_model=selected_output_model,
            prompt_file=prompt_file,
            source_model=source_model,
            api_model=model,
        )
        if error is not None:
            stats.parts_errors += 1
            logger.error("Skipping source part %s: %s", part_file, error)
            continue
        assert state is not None
        part_batch_jobs = build_statement_batch_jobs(
            part_jobs, batch_char_limit=batch_char_limit
        )
        states[part_file] = state
        batch_jobs.extend(part_batch_jobs)
        stats.invalid_source_entries += state.invalid_source_entries
        stats.statements_total += len(part_jobs)
        stats.request_batches_total += len(part_batch_jobs)

    if dry_run:
        summary_lines = [
            f"Source parts found: {stats.parts_found}",
            f"Already processed:  {stats.parts_skipped}",
            f"Would process:      {len(states)}",
            f"Load errors:        {stats.parts_errors}",
            f"Statement requests: {stats.statements_total}",
            f"API batches:        {stats.request_batches_total}",
            f"Invalid entries:    {stats.invalid_source_entries}",
            f"Concurrency:        {concurrency}",
        ]
        if batch_char_limit is not None:
            summary_lines.append(f"Batch char limit:   {batch_char_limit}")
        print_dry_run_report(
            summary_lines,
            list(states),
            preview_formatter=lambda part_file: f"  {part_file}",
        )
        return stats

    if not states:
        logger.info("All matching parts already processed or invalid.")
        return stats

    client = get_client()

    async def run_batch_job(
        batch_job: StatementBatchJob, idx: int, total: int
    ) -> list[dict[str, Any]]:
        return await _process_statement_batch_job_body(
            client,
            batch_job,
            system_prompt,
            model,
            idx,
            total,
        )

    results = await run_llm_jobs(
        batch_jobs,
        run_batch_job,
        concurrency=concurrency,
        delay_between_starts=delay,
        delay_after_success=delay_after_request,
        stop_requested=is_shutdown_requested,
    )

    log_llm_result_summary(
        logger,
        results_count=len(results),
        scheduled_count=len(batch_jobs),
        result_log_template="Processing %d statement batch results...",
    )

    for result in results:
        if result.succeeded:
            batch_results = result.value
        else:
            error = result.error or "Statement batch job failed"
            if error != "Shutdown requested":
                logger.error("Statement task failed with exception: %s", error)
            batch_results = _batch_error_results(result.item, error)

        validated_results = _validate_statement_batch_results(
            result.item, batch_results, states
        )
        for part_path, statement_index, statement_result in validated_results:
            states[part_path].results_by_index[statement_index] = statement_result
            if statement_result.get("error") is None:
                stats.statements_succeeded += 1
            elif statement_result.get("error") != "Shutdown requested":
                stats.statements_failed += 1

    for state in states.values():
        expected_count = state.total_statements - state.invalid_source_entries
        if len(state.results_by_index) != expected_count:
            stats.parts_errors += 1
            logger.warning(
                "Skipping incomplete audit write for %s (%d/%d completed)",
                state.source_part_path.name,
                len(state.results_by_index),
                expected_count,
            )
            continue
        success_count, error_count = write_part_audit(state)
        stats.parts_processed += 1
        logger.info(
            "Wrote audit: %s (success=%d, errors=%d, invalid_source_entries=%d)",
            state.output_path,
            success_count,
            error_count,
            state.invalid_source_entries,
        )

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit statement reference objects with concurrent LiteLLM requests.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/1-100 --prompt doc_processing/research_pipeline/s04_llm_inference/prompts/extract_refs.md

    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/1-100 --prompt doc_processing/research_pipeline/s04_llm_inference/prompts/extract_refs.md --source-model GLM-5

    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/.../llm_output/GLM-5/2012.40078_part_002.json --prompt doc_processing/research_pipeline/s04_llm_inference/prompts/extract_refs.md --force

    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/1-100 --prompt doc_processing/research_pipeline/s04_llm_inference/prompts/extract_refs.md --batch-char-limit 5000
        """,
    )
    parser.add_argument(
        "input_paths",
        nargs="+",
        type=Path,
        help="One or more source part files, source model dirs, llm_output dirs, paper dirs, or processed roots.",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=Path,
        default=DEFAULT_PROMPT_FILE,
        help=f"Path to system prompt file (default: {DEFAULT_PROMPT_FILE})",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help=f"Model to use via LiteLLM (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--source-model",
        default=DEFAULT_SOURCE_MODEL,
        help=f"Source model directory to read from (default: {DEFAULT_SOURCE_MODEL})",
    )
    parser.add_argument(
        "--output-model",
        default=None,
        help="Output model directory name (default: reference-audit-<sanitized api model>)",
    )
    parser.add_argument(
        "--concurrency",
        "-c",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Number of concurrent requests (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--delay",
        "-d",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=f"Delay between starting requests in seconds (default: {DEFAULT_DELAY_SECONDS})",
    )
    parser.add_argument(
        "--delay-after-request",
        type=float,
        default=DEFAULT_DELAY_AFTER_REQUEST,
        help=f"Delay after a request finishes before starting next (default: {DEFAULT_DELAY_AFTER_REQUEST})",
    )
    parser.add_argument(
        "--batch-char-limit",
        type=int,
        default=DEFAULT_BATCH_CHAR_LIMIT,
        help=(
            "Greedily batch statements within each source part until the serialized request payload would exceed "
            f"this character limit (default: {DEFAULT_BATCH_CHAR_LIMIT}). "
            "A single oversized statement is still sent on its own."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without making API calls",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Reprocess parts even if audit output already exists",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    configure_cli_logging(verbose=args.verbose)

    if not validate_input_paths(args.input_paths, logger):
        return 1

    output_model = (
        args.output_model or f"reference-audit-{sanitize_model_name(args.model)}"
    )

    setup_runner_signal_handlers(logger)

    try:
        stats = asyncio.run(
            process_files_async(
                input_paths=args.input_paths,
                prompt_file=args.prompt,
                model=args.model,
                source_model=args.source_model,
                output_model=output_model,
                delay=args.delay,
                delay_after_request=args.delay_after_request,
                concurrency=args.concurrency,
                batch_char_limit=args.batch_char_limit,
                dry_run=args.dry_run,
                skip_existing=not args.force,
            )
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        return 130

    if not args.dry_run:
        print("\n=== Complete ===")
        print(f"Processed parts:  {stats.parts_processed}")
        print(f"Skipped parts:    {stats.parts_skipped}")
        print(f"Part errors:      {stats.parts_errors}")
        print(f"API batches:      {stats.request_batches_total}")
        print(f"Statement total:  {stats.statements_total}")
        print(f"Statement success:{stats.statements_succeeded}")
        print(f"Statement failed: {stats.statements_failed}")
        print(f"Invalid entries:  {stats.invalid_source_entries}")

    return 1 if (stats.parts_errors > 0 or stats.statements_failed > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
