"""Audit extracted statement reference objects with an LLM.

This script reads normalized statement extraction payloads from
``llm_output/<source-model>/*_part_*.json``, sends one request per statement or
per statement batch, and writes one aggregate audit report per source part into
a sibling model directory. Audit results are separate artifacts: they assess
references and equation tags from extraction output without mutating the source
extraction JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from doc_processing.llm_io.client_config import build_client_config
from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs
from doc_processing.llm_io.litellm_client import send_llm_request
from doc_processing.llm_io.payloads import extract_response_text, normalize_llm_payload

from ..config import ResearchLlmSettings
from ..llm_artifacts.model_paths import (
    extract_paper_id_from_part,
    llm_output_path_for_reference_audit,
    sanitize_model_name,
)
from .reference_audit_batch_validation import validate_statement_batch_results
from .runner_helpers import (
    collect_source_part_files,
    configure_cli_logging,
    find_source_part_files,  # noqa: F401 - re-exported for existing imports
    log_llm_result_summary,
    partition_existing_outputs,
    publish_resumable_json,
    print_dry_run_report,
    resumable_json_is_complete,
    setup_runner_signal_handlers,
    validate_input_paths,
)
from .shutdown import is_shutdown_requested

DEFAULT_MODEL = "GLM-5"
DEFAULT_SOURCE_MODEL = "GLM-5"  # where to read the parts jsons
DEFAULT_PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "extract_refs.md"
DEFAULT_DELAY_SECONDS = 15.0
DEFAULT_SUCCESS_COOLDOWN_SECONDS = 5.0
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
    """One extracted statement projected into the reference-audit request shape.

    The request intentionally includes statement, proof, equations, and existing
    references because the audit stage checks extraction output; it does not
    redact or regenerate the source extraction artifact.
    """

    source_part_path: Path
    output_path: Path
    part_file: str
    paper_id: str
    statement_index: int
    statement_type: str
    author_label: str | None
    system_number: str | None
    statement: Any
    proof: str | None
    equations: list[str]
    references: list[dict[str, Any]]

    @classmethod
    def from_valid_source_entry(
        cls,
        source_part_path: Path,
        output_path: Path,
        statement_index: int,
        source_entry: dict[str, Any],
    ) -> StatementJob:
        raw_references = source_entry.get("references")
        references = (
            [dict(ref) for ref in raw_references if isinstance(ref, dict)]
            if isinstance(raw_references, list)
            else []
        )
        return cls(
            source_part_path=source_part_path,
            output_path=output_path,
            part_file=source_part_path.name,
            paper_id=extract_paper_id_from_part(source_part_path),
            statement_index=statement_index,
            statement_type=normalize_optional_str(source_entry.get("type"))
            or "Statement",
            author_label=normalize_optional_str(source_entry.get("author_label")),
            system_number=normalize_optional_str(source_entry.get("system_number")),
            statement=source_entry.get("statement"),
            proof=source_entry.get("proof")
            if isinstance(source_entry.get("proof"), str)
            else None,
            equations=normalize_string_list(source_entry.get("equations")),
            references=references,
        )

    @property
    def statement_name(self) -> str:
        if self.author_label:
            return f"{self.statement_type} {self.author_label}"
        if self.system_number:
            return f"{self.statement_type} {self.system_number}"
        return f"{self.statement_type} {self.part_file}#{self.statement_index}"

    @property
    def request_payload(self) -> dict[str, Any]:
        """Return the JSON object sent to the LLM for this statement."""
        return {
            "paper_id": self.paper_id,
            "part_file": self.part_file,
            "statement_index": self.statement_index,
            "statement_name": self.statement_name,
            "type": self.statement_type,
            "author_label": self.author_label,
            "system_number": self.system_number,
            "statement": self.statement,
            "proof": self.proof,
            "equations": list(self.equations),
            "references": [dict(ref) for ref in self.references],
        }

    def to_result(
        self,
        *,
        response: Any,
        audited_references: list[dict[str, Any]] | None,
        audited_equations: list[str] | None,
        usage: Any,
        finish_reason: str | None,
        raw_response_chars: int | None,
        error: str | None,
    ) -> dict[str, Any]:
        """Build the per-statement row stored inside the part-level audit file."""
        return {
            "source_part_path": str(self.source_part_path),
            "statement_index": self.statement_index,
            "statement_name": self.statement_name,
            "type": self.statement_type,
            "author_label": self.author_label,
            "system_number": self.system_number,
            "request": self.request_payload,
            "response": response,
            "audited_references": audited_references,
            "audited_equations": audited_equations,
            "usage": usage,
            "finish_reason": finish_reason,
            "raw_response_chars": raw_response_chars,
            "error": error,
        }


@dataclass(slots=True)
class StatementBatchJob:
    """Scheduler unit for one or more statements from the same source part.

    Batches never cross source-part boundaries because the writer emits one
    complete audit report per part and validates results by statement index.
    """

    source_part_path: Path
    output_path: Path
    part_file: str
    paper_id: str
    statement_jobs: list[StatementJob]
    uses_batch_schema: bool

    @classmethod
    def from_jobs(
        cls, statement_jobs: list[StatementJob], *, uses_batch_schema: bool
    ) -> StatementBatchJob:
        if not statement_jobs:
            raise ValueError("statement_jobs must not be empty")
        copied_jobs = list(statement_jobs)
        if not uses_batch_schema and len(copied_jobs) != 1:
            raise ValueError(
                "non-batched StatementBatchJob requires exactly one statement job"
            )

        first_job = copied_jobs[0]
        for field_name in (
            "source_part_path",
            "output_path",
            "part_file",
            "paper_id",
        ):
            expected_value = getattr(first_job, field_name)
            if any(getattr(job, field_name) != expected_value for job in copied_jobs):
                raise ValueError(f"statement_jobs must share {field_name}")

        statement_indices = [job.statement_index for job in copied_jobs]
        if len(set(statement_indices)) != len(statement_indices):
            raise ValueError(
                "statement_jobs must not contain duplicate statement_index values"
            )

        return cls(
            source_part_path=first_job.source_part_path,
            output_path=first_job.output_path,
            part_file=first_job.part_file,
            paper_id=first_job.paper_id,
            statement_jobs=copied_jobs,
            uses_batch_schema=uses_batch_schema,
        )

    @property
    def batch_size(self) -> int:
        return len(self.statement_jobs)

    @property
    def statement_indices(self) -> list[int]:
        return [job.statement_index for job in self.statement_jobs]

    @property
    def request_payload(self) -> dict[str, Any]:
        """Return either a single-statement payload or a batched payload wrapper."""
        if not self.uses_batch_schema:
            return self.statement_jobs[0].request_payload
        return {"statements": [job.request_payload for job in self.statement_jobs]}

    @property
    def request_char_count(self) -> int:
        return request_payload_char_count(self.request_payload)

    def parse_response_items(
        self, parsed_response: list[dict[str, Any]]
    ) -> tuple[dict[int, dict[str, Any]] | None, str | None]:
        """Map a batched model response back to scheduled statement indices."""
        expected_indices = self.statement_indices
        expected_index_set = set(expected_indices)

        if len(parsed_response) != len(self.statement_jobs):
            return None, "batched_response_length_mismatch"

        if all(
            isinstance(item.get("statement_index"), int) for item in parsed_response
        ):
            parsed_by_index: dict[int, dict[str, Any]] = {}
            for item in parsed_response:
                statement_index = item["statement_index"]
                references, equations, error = extract_audited_fields_from_item(
                    item, context="batched_item"
                )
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
            self.statement_jobs, parsed_response, strict=True
        ):
            references, equations, error = extract_audited_fields_from_item(
                item, context="batched_item"
            )
            if error is not None:
                return None, error
            parsed_by_index[statement_job.statement_index] = {
                "statement_index": statement_job.statement_index,
                "references": references or [],
                "equations": equations or [],
            }
        return parsed_by_index, None


@dataclass(slots=True)
class PartAuditState:
    """In-memory accumulator for the single audit artifact written per part."""

    source_part_path: Path
    output_path: Path
    prompt_file: Path
    source_model: str
    api_model: str
    total_statements: int
    source_sha256: str
    resume_identity: dict[str, Any] = field(default_factory=dict)
    invalid_source_entries: int = 0
    results_by_index: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def attempted_statements(self) -> int:
        return len(self.results_by_index)


@dataclass(slots=True)
class RunStats:
    """Counters reported by the CLI without becoming part of persisted output."""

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


def parse_reference_response(
    source_file: str, completion: dict[str, Any]
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None, str | None]:
    """Normalize the raw completion and require the audit response list shape."""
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
    """Append the batch response contract only when batch mode is enabled."""
    if batch_char_limit is None:
        return prompt_text
    return f"{prompt_text.rstrip()}\n{BATCH_PROMPT_SUFFIX}"


def request_payload_char_count(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def build_statement_batch_jobs(
    statement_jobs: list[StatementJob], batch_char_limit: int | None
) -> list[StatementBatchJob]:
    """Group statements by serialized request size without splitting a statement."""
    if batch_char_limit is not None and batch_char_limit < 1:
        raise ValueError("batch_char_limit must be a positive integer")

    if batch_char_limit is None:
        return [
            StatementBatchJob.from_jobs([job], uses_batch_schema=False)
            for job in statement_jobs
        ]

    batch_jobs: list[StatementBatchJob] = []
    current_batch: list[StatementJob] = []

    for statement_job in statement_jobs:
        if not current_batch:
            current_batch = [statement_job]
            continue

        candidate_jobs = [*current_batch, statement_job]
        candidate_batch = StatementBatchJob.from_jobs(
            candidate_jobs, uses_batch_schema=True
        )
        # Character count is a provider-agnostic guardrail for prompt size; an
        # oversized single statement still runs alone so the audit can report it.
        if candidate_batch.request_char_count <= batch_char_limit:
            current_batch = candidate_jobs
            continue

        batch_jobs.append(
            StatementBatchJob.from_jobs(current_batch, uses_batch_schema=True)
        )
        current_batch = [statement_job]

    if current_batch:
        batch_jobs.append(
            StatementBatchJob.from_jobs(current_batch, uses_batch_schema=True)
        )

    return batch_jobs


def extract_audited_fields_from_item(
    item: dict[str, Any],
    *,
    context: str,
) -> tuple[list[dict[str, Any]] | None, list[str] | None, str | None]:
    references = item.get("references")
    if references is None:
        normalized_references: list[dict[str, Any]] = []
    elif not isinstance(references, list):
        if context == "batched_item":
            return None, None, "batched_response_references_not_list"
        return None, None, "response_references_not_list"
    elif not all(isinstance(ref, dict) for ref in references):
        if context == "batched_item":
            return None, None, "batched_response_references_contains_non_object_items"
        return None, None, "response_references_not_list"
    else:
        normalized_references = [dict(ref) for ref in references]

    equations = item.get("equations")
    if equations is None:
        normalized_equations: list[str] = []
    elif not isinstance(equations, list):
        if context == "batched_item":
            return None, None, "batched_response_equations_not_list"
        return None, None, "response_equations_not_list"
    elif not all(isinstance(equation, str) for equation in equations):
        if context == "batched_item":
            return None, None, "batched_response_equations_contains_non_string_items"
        return None, None, "response_equations_not_list"
    else:
        normalized_equations = normalize_string_list(equations)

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


def _build_part_jobs(
    part_file: Path,
    output_model: str,
    prompt_file: Path,
    source_model: str,
    api_model: str,
    resume_identity: dict[str, Any],
) -> tuple[PartAuditState | None, list[StatementJob], str | None]:
    """Load one extraction part and create auditable statement jobs from it."""
    try:
        source_bytes = part_file.read_bytes()
        payload = json.loads(source_bytes)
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
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        resume_identity=resume_identity,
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

        jobs.append(
            StatementJob.from_valid_source_entry(
                source_part_path=part_file,
                output_path=output_path,
                statement_index=statement_index,
                source_entry=dict(item),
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
    """Run one reference-audit API request and return per-statement result rows."""
    statement_indices = batch_job.statement_indices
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

    # The audit payload is sent as structured JSON so downstream validation can
    # route every response back to the exact extraction statement it assessed.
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

    request_summary = ""
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens", "?")
        completion_tokens = usage.get("completion_tokens", "?")
        request_summary = f" (prompt: {prompt_tokens}, completion: {completion_tokens}, {elapsed:.1f}s)"
    else:
        request_summary = f" ({elapsed:.1f}s)"

    batched_results: dict[int, dict[str, Any]] | None = None
    if parse_error is None and batch_job.uses_batch_schema:
        assert parsed_response is not None
        batched_results, parse_error = batch_job.parse_response_items(parsed_response)

    if parse_error is None:
        logger.info(
            "  -> Parsed: %s statements=%s%s",
            batch_job.part_file,
            statement_indices,
            request_summary,
        )
    else:
        logger.warning(
            "  -> Parse error: %s statements=%s: %s%s",
            batch_job.part_file,
            statement_indices,
            parse_error,
            request_summary,
        )

    if parse_error is not None:
        return [
            statement_job.to_result(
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

    if batch_job.uses_batch_schema:
        assert batched_results is not None
        results: list[dict[str, Any]] = []
        for statement_job in batch_job.statement_jobs:
            statement_result = batched_results[statement_job.statement_index]
            results.append(
                statement_job.to_result(
                    response=statement_result,
                    audited_references=statement_result.get("references"),
                    audited_equations=statement_result.get("equations"),
                    usage=usage,
                    finish_reason=finish_reason,
                    raw_response_chars=raw_response_chars
                    if isinstance(raw_response_chars, int)
                    else None,
                    error=None,
                )
            )
        return results

    assert parsed_response is not None
    audited_references, audited_equations, audit_error = (
        extract_audited_fields_from_response_items(parsed_response)
    )
    return [
        batch_job.statement_jobs[0].to_result(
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
        statement_job.to_result(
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


def write_part_audit(state: PartAuditState) -> tuple[int, int]:
    """Persist one complete audit report for a source part."""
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
    publish_resumable_json(
        state.output_path,
        output_data,
        source_path=state.source_part_path,
        source_sha256=state.source_sha256,
        identity=state.resume_identity,
    )
    return success_count, error_count


async def process_files_async(
    input_paths: list[Path],
    prompt_file: Path,
    model: str,
    source_model: str = DEFAULT_SOURCE_MODEL,
    output_model: str | None = None,
    delay: float = DEFAULT_DELAY_SECONDS,
    success_cooldown_seconds: float = DEFAULT_SUCCESS_COOLDOWN_SECONDS,
    concurrency: int = DEFAULT_CONCURRENCY,
    batch_char_limit: int | None = DEFAULT_BATCH_CHAR_LIMIT,
    dry_run: bool = False,
    skip_existing: bool = True,
    api_key: str | None = None,
    llm_retries_after_initial: int | None = None,
) -> RunStats:
    """Run reference audit jobs and write only complete part-level artifacts."""
    settings = (
        ResearchLlmSettings()
        if llm_retries_after_initial is None
        else ResearchLlmSettings(llm_retries_after_initial=llm_retries_after_initial)
    )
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

    resume_identity: dict[str, Any] = {
        "artifact_kind": "reference_audit",
        "api_model": model,
        "source_model": source_model,
        "output_model": selected_output_model,
        "prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "batch_char_limit": batch_char_limit,
    }

    part_files = collect_source_part_files(input_paths, source_model)
    stats = RunStats(parts_found=len(part_files))

    if not part_files:
        joined_paths = ", ".join(str(path) for path in input_paths)
        logger.error("No source part JSON files found under: %s", joined_paths)
        return stats

    logger.info("Found %d source part files to check", len(part_files))

    def output_is_complete(source_path: Path, output_path: Path) -> bool:
        try:
            source_bytes = source_path.read_bytes()
            source_payload = json.loads(source_bytes)
            if not isinstance(source_payload, dict):
                return False
            source_response = source_payload.get("response")
            if not isinstance(source_response, list):
                return False
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False

        scheduled_indices = {
            statement_index
            for statement_index, item in enumerate(source_response)
            if warning_for_statement_entry(item)[1]
        }
        current_source_sha256 = hashlib.sha256(source_bytes).hexdigest()

        def validate(payload: object) -> bool:
            if not isinstance(payload, dict):
                return False
            required = {
                "source_part_file",
                "source_model",
                "api_model",
                "total_statements",
                "attempted_statements",
                "success_count",
                "error_count",
                "invalid_source_entries",
                "results",
            }
            if not required.issubset(payload):
                return False
            counts = [
                payload.get("total_statements"),
                payload.get("attempted_statements"),
                payload.get("success_count"),
                payload.get("error_count"),
                payload.get("invalid_source_entries"),
            ]
            if any(type(value) is not int or value < 0 for value in counts):
                return False
            total, attempted, succeeded, failed, invalid = counts
            results = payload.get("results")
            result_fields = {
                "source_part_path",
                "statement_index",
                "statement_name",
                "type",
                "request",
                "response",
                "audited_references",
                "audited_equations",
                "error",
            }
            if not isinstance(results, list) or any(
                not isinstance(result, dict)
                or not result_fields.issubset(result)
                or result.get("source_part_path") != str(source_path)
                or type(result.get("statement_index")) is not int
                or not isinstance(result.get("request"), dict)
                or (
                    result.get("error") is None
                    and (
                        not isinstance(result.get("audited_references"), list)
                        or not isinstance(result.get("audited_equations"), list)
                    )
                )
                or (
                    result.get("error") is not None
                    and not isinstance(result.get("error"), str)
                )
                for result in results
            ):
                return False
            statement_indices = [result["statement_index"] for result in results]
            actual_successes = sum(result["error"] is None for result in results)
            return (
                payload.get("source_part_file") == str(source_path)
                and payload.get("source_model") == source_model
                and payload.get("api_model") == model
                and total == len(source_response)
                and len(results) == attempted
                and len(set(statement_indices)) == len(statement_indices)
                and set(statement_indices) == scheduled_indices
                and attempted + invalid == total
                and succeeded + failed == attempted
                and actual_successes == succeeded
            )

        return resumable_json_is_complete(
            source_path,
            output_path,
            identity=resume_identity,
            validate_payload=validate,
            current_source_sha256=current_source_sha256,
        )

    part_output_jobs, stats.parts_skipped = partition_existing_outputs(
        part_files,
        lambda part_file: llm_output_path_for_reference_audit(
            part_file, selected_output_model
        ),
        skip_existing=skip_existing,
        is_complete=output_is_complete,
        logger=logger,
        skip_log_message="Skipping (validated audit complete): %s",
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
            resume_identity=resume_identity,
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

    if not api_key:
        raise ValueError("A LiteLLM API key is required for reference audit requests.")
    required_api_key: str = api_key
    client = build_client_config(
        api_key=required_api_key,
        retries_after_initial=settings.llm_retries_after_initial,
    )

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
        success_cooldown_seconds=success_cooldown_seconds,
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

        validated_results = validate_statement_batch_results(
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
            # A shutdown or failed batch can leave a part partially audited. The
            # writer skips it instead of publishing a report that looks complete.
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
    python -m research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/1-100 --prompt research_pipeline/s04_llm_inference/prompts/extract_refs.md

    python -m research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/1-100 --prompt research_pipeline/s04_llm_inference/prompts/extract_refs.md --source-model GLM-5

    python -m research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/.../llm_output/GLM-5/2012.40078_part_002.json --prompt research_pipeline/s04_llm_inference/prompts/extract_refs.md --force

    python -m research_pipeline.s04_llm_inference.run_llm_reference_audit \\
        ../processed_output/1-100 --prompt research_pipeline/s04_llm_inference/prompts/extract_refs.md --batch-char-limit 5000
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
        "--success-cooldown-seconds",
        type=float,
        default=DEFAULT_SUCCESS_COOLDOWN_SECONDS,
        help=f"Cooldown in seconds after a successful request while holding the worker slot (default: {DEFAULT_SUCCESS_COOLDOWN_SECONDS})",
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
        "--api-key",
        type=str,
        default=None,
        help="LiteLLM API key required for non-dry-run requests that process work",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    parser.add_argument(
        "--llm-retries-after-initial",
        type=int,
        choices=range(11),
        default=None,
        help="Retries after the initial request (environment/.env default: 2)",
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
                success_cooldown_seconds=args.success_cooldown_seconds,
                concurrency=args.concurrency,
                batch_char_limit=args.batch_char_limit,
                dry_run=args.dry_run,
                skip_existing=not args.force,
                api_key=args.api_key,
                llm_retries_after_initial=args.llm_retries_after_initial,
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
