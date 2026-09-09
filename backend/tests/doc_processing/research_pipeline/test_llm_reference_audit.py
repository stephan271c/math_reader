from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from doc_processing.llm_io.jobs import LLMJobResult
from doc_processing.research_pipeline.llm_artifacts.model_paths import (
    llm_output_path_for_reference_audit,
)
from doc_processing.research_pipeline.s04_llm_inference.reference_audit_batch_validation import (
    validate_statement_batch_results,
)
from doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit import (
    PartAuditState,
    StatementBatchJob,
    StatementJob,
    parse_reference_response,
    process_files_async,
)
from doc_processing.research_pipeline.s04_llm_inference.runner_helpers import (
    resume_manifest_path,
    sha256_file,
)


class OpenRouterReferenceAuditTests(unittest.TestCase):
    def _setup_part_tree(self, root: Path) -> tuple[Path, Path, Path]:
        model_dir = (
            root / "processed_output" / "1-100" / "2012.34567" / "llm_output" / "GLM-5"
        )
        model_dir.mkdir(parents=True, exist_ok=True)
        part_file = model_dir / "2012.34567_part_001.json"
        part_file.write_text("{}", encoding="utf-8")
        prompt_file = root / "prompt.md"
        prompt_file.write_text("system prompt", encoding="utf-8")
        return model_dir, part_file, prompt_file

    def _write_single_statement_payload(self, part_file: Path) -> None:
        part_file.write_text(
            json.dumps(
                {
                    "source_file": "dummy.md",
                    "response": [
                        {
                            "type": "Remark",
                            "author_label": "1.1",
                            "system_number": "1.1",
                            "statement": "Only statement.",
                            "proof": None,
                            "references": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    def _write_two_statement_payload(self, part_file: Path) -> None:
        part_file.write_text(
            json.dumps(
                {
                    "source_file": "dummy.md",
                    "response": [
                        {
                            "type": "Remark",
                            "author_label": "1.1",
                            "system_number": "1.1",
                            "statement": "First statement.",
                            "proof": None,
                            "references": [],
                        },
                        {
                            "type": "Lemma",
                            "author_label": "1.2",
                            "system_number": "1.2",
                            "statement": "Second statement.",
                            "proof": None,
                            "references": [],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

    def _statement_job(
        self,
        *,
        source_part_path: Path | None = None,
        output_path: Path | None = None,
        part_file: str = "paper_part_001.json",
        paper_id: str = "paper",
        statement_index: int = 0,
        statement: str = "A statement.",
    ) -> StatementJob:
        return StatementJob(
            source_part_path=source_part_path or Path("paper_part_001.json"),
            output_path=output_path or Path("paper_part_001.reference_audit.json"),
            part_file=part_file,
            paper_id=paper_id,
            statement_index=statement_index,
            statement_type="Remark",
            author_label=None,
            system_number=None,
            statement=statement,
            proof=None,
            equations=[],
            references=[],
        )

    def _part_audit_state(self, source_part_path: Path) -> PartAuditState:
        return PartAuditState(
            source_part_path=source_part_path,
            output_path=Path("paper_part_001.reference_audit.json"),
            prompt_file=Path("prompt.md"),
            source_model="GLM-5",
            api_model="GLM-5",
            total_statements=1,
            source_sha256="0" * 64,
        )

    def _validate_batch_results(
        self,
        batch_results: object,
        *,
        statement_jobs: list[StatementJob] | None = None,
    ) -> list[tuple[Path, int, dict[str, object]]]:
        jobs = statement_jobs or [
            self._statement_job(source_part_path=Path("paper_part_001.json"))
        ]
        batch_job = StatementBatchJob.from_jobs(jobs, batched_request=True)
        return validate_statement_batch_results(
            batch_job,
            batch_results,
            {
                job.source_part_path: self._part_audit_state(job.source_part_path)
                for job in jobs
            },
        )

    def test_statement_name_and_request_payload(self) -> None:
        statement = {
            "type": "Remark",
            "author_label": "3.2",
            "system_number": "3.2",
            "statement": "A statement.",
            "proof": None,
            "references": [
                {
                    "raw": "Assumption 3.1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "3.1",
                }
            ],
        }

        source_part_path = Path("paper_part_001.json")
        job = StatementJob.from_valid_source_entry(
            source_part_path=source_part_path,
            output_path=Path("paper_part_001.reference_audit.json"),
            statement_index=4,
            source_entry=statement,
        )
        payload = job.request_payload

        self.assertEqual(job.statement_name, "Remark 3.2")
        self.assertEqual(payload["statement_name"], "Remark 3.2")
        self.assertEqual(payload["paper_id"], "paper")
        self.assertEqual(payload["statement_index"], 4)
        self.assertIsNone(payload["proof"])
        self.assertEqual(payload["references"][0]["target"], "3.1")

        payload["references"][0]["target"] = "mutated"
        self.assertEqual(job.request_payload["references"][0]["target"], "3.1")

        result = job.to_result(
            response=[{"references": []}],
            audited_references=[],
            audited_equations=[],
            usage={"total_tokens": 3},
            finish_reason="stop",
            raw_response_chars=42,
            error=None,
        )
        self.assertEqual(result["source_part_path"], str(source_part_path))
        self.assertEqual(result["statement_name"], "Remark 3.2")
        self.assertEqual(result["type"], "Remark")
        self.assertEqual(result["author_label"], "3.2")
        self.assertEqual(result["system_number"], "3.2")
        self.assertEqual(result["request"]["references"][0]["target"], "3.1")
        self.assertEqual(result["usage"]["total_tokens"], 3)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["raw_response_chars"], 42)
        self.assertIsNone(result["error"])

    def test_statement_batch_job_rejects_empty_jobs(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "^statement_jobs must not be empty$",
        ):
            StatementBatchJob.from_jobs([], batched_request=True)

    def test_statement_batch_job_rejects_multiple_non_batched_jobs(self) -> None:
        job_a = self._statement_job(statement_index=0)
        job_b = self._statement_job(statement_index=1)

        with self.assertRaisesRegex(
            ValueError,
            "non-batched StatementBatchJob requires exactly one statement job",
        ):
            StatementBatchJob.from_jobs([job_a, job_b], batched_request=False)

    def test_statement_batch_job_rejects_mixed_source_part_path(self) -> None:
        job_a = self._statement_job(statement_index=0)
        job_b = self._statement_job(
            source_part_path=Path("other_part_001.json"),
            statement_index=1,
        )

        with self.assertRaisesRegex(ValueError, "source_part_path"):
            StatementBatchJob.from_jobs([job_a, job_b], batched_request=True)

    def test_statement_batch_job_rejects_mixed_output_path(self) -> None:
        job_a = self._statement_job(statement_index=0)
        job_b = self._statement_job(
            output_path=Path("other.reference_audit.json"),
            statement_index=1,
        )

        with self.assertRaisesRegex(ValueError, "output_path"):
            StatementBatchJob.from_jobs([job_a, job_b], batched_request=True)

    def test_statement_batch_job_rejects_mixed_paper_id_or_part_file(self) -> None:
        job_a = self._statement_job(statement_index=0)
        cases = {
            "paper_id": self._statement_job(
                paper_id="other-paper",
                statement_index=1,
            ),
            "part_file": self._statement_job(
                part_file="other_part_001.json",
                statement_index=1,
            ),
        }

        for field_name, job_b in cases.items():
            with self.subTest(field_name=field_name):
                with self.assertRaisesRegex(ValueError, field_name):
                    StatementBatchJob.from_jobs([job_a, job_b], batched_request=True)

    def test_statement_batch_job_rejects_duplicate_statement_indices(self) -> None:
        job_a = self._statement_job(statement="First statement.", statement_index=0)
        job_b = self._statement_job(statement="Second statement.", statement_index=0)

        with self.assertRaisesRegex(ValueError, "duplicate statement_index"):
            StatementBatchJob.from_jobs([job_a, job_b], batched_request=True)

    def test_statement_batch_job_single_non_batched_payload(self) -> None:
        source_jobs = [self._statement_job(statement_index=2)]
        batch_job = StatementBatchJob.from_jobs(source_jobs, batched_request=False)

        self.assertEqual(batch_job.request_payload, source_jobs[0].request_payload)
        source_jobs.append(self._statement_job(statement_index=3))
        self.assertEqual(batch_job.batch_size, 1)

    def test_statement_batch_job_multi_batched_payload(self) -> None:
        job_a = self._statement_job(statement_index=0)
        job_b = self._statement_job(statement_index=1)

        batch_job = StatementBatchJob.from_jobs([job_a, job_b], batched_request=True)

        self.assertEqual(
            batch_job.request_payload,
            {"statements": [job_a.request_payload, job_b.request_payload]},
        )

    def test_process_files_async_writes_aggregate_and_preserves_parse_failures(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, part_file, prompt_file = self._setup_part_tree(root)
            payload = {
                "source_file": "dummy.md",
                "response": [
                    {
                        "type": "Remark",
                        "author_label": "3.2",
                        "system_number": "3.2",
                        "statement": "First statement.",
                        "proof": None,
                        "references": [
                            {
                                "raw": "Assumption 3.1",
                                "kind": "absolute",
                                "citation": None,
                                "target": "3.1",
                            }
                        ],
                    },
                    "invalid",
                    {
                        "type": "Lemma",
                        "author_label": None,
                        "system_number": "4.1",
                        "statement": None,
                        "proof": "By Theorem 2.",
                        "references": [],
                    },
                ],
            }
            part_file.write_text(json.dumps(payload), encoding="utf-8")

            success_completion = {
                "model": "GLM-5",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": (
                                '[{"raw":"Assumption 3.1","kind":"absolute","citation":null,"target":"3.1"}]'
                            )
                        },
                    }
                ],
            }
            parse_failure_completion = {
                "model": "GLM-5",
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 5,
                    "total_tokens": 12,
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "not json"},
                    }
                ],
            }

            with (
                patch.dict(
                    os.environ,
                    {
                        "LLM_SECRET_ENCRYPTION_KEY": "invalid",
                        "LLM_RETRIES_AFTER_INITIAL": "4",
                    },
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client",
                    return_value=object(),
                ) as client_factory,
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.send_llm_request",
                    new=AsyncMock(
                        side_effect=[success_completion, parse_failure_completion]
                    ),
                ),
            ):
                stats = asyncio.run(
                    process_files_async(
                        input_paths=[root],
                        prompt_file=prompt_file,
                        model="GLM-5",
                        source_model="GLM-5",
                        output_model="reference-audit-GLM-5",
                        delay=0,
                        delay_after_request=0,
                        concurrency=2,
                        batch_char_limit=None,
                        dry_run=False,
                        skip_existing=True,
                        api_key="key",
                    )
                )

            client_factory.assert_called_once_with(
                api_key="key", retries_after_initial=4
            )
            self.assertEqual(stats.parts_processed, 1)
            self.assertEqual(stats.parts_errors, 0)
            self.assertEqual(stats.statements_total, 2)
            self.assertEqual(stats.statements_succeeded, 1)
            self.assertEqual(stats.statements_failed, 1)
            self.assertEqual(stats.invalid_source_entries, 1)

            audit_path = llm_output_path_for_reference_audit(
                part_file, "reference-audit-GLM-5"
            )
            written = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(written["total_statements"], 3)
            self.assertEqual(written["attempted_statements"], 2)
            self.assertEqual(written["success_count"], 1)
            self.assertEqual(written["error_count"], 1)
            self.assertEqual(written["invalid_source_entries"], 1)
            self.assertEqual(
                [item["statement_index"] for item in written["results"]], [0, 2]
            )
            self.assertEqual(written["results"][0]["response"][0]["target"], "3.1")
            self.assertIsNone(written["results"][1]["request"]["statement"])
            self.assertEqual(written["results"][1]["request"]["proof"], "By Theorem 2.")
            self.assertIsNone(written["results"][1]["response"])
            self.assertEqual(written["results"][1]["usage"]["total_tokens"], 12)
            self.assertEqual(written["results"][1]["finish_reason"], "stop")
            self.assertGreater(written["results"][1]["raw_response_chars"], 0)
            self.assertIsNotNone(written["results"][1]["error"])

    def test_process_files_async_skip_existing_and_force_reprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, part_file, prompt_file = self._setup_part_tree(root)
            payload = {
                "source_file": "dummy.md",
                "response": [
                    {
                        "type": "Remark",
                        "author_label": "1.1",
                        "system_number": "1.1",
                        "statement": "Only statement.",
                        "proof": None,
                        "references": [],
                    }
                ],
            }
            part_file.write_text(json.dumps(payload), encoding="utf-8")
            completion = {
                "model": "GLM-5",
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
                "choices": [{"finish_reason": "stop", "message": {"content": "[]"}}],
            }
            send_mock = AsyncMock(return_value=completion)
            with (
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client",
                    return_value=object(),
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.send_llm_request",
                    new=send_mock,
                ),
            ):
                initial_stats = asyncio.run(
                    process_files_async(
                        input_paths=[root],
                        prompt_file=prompt_file,
                        model="GLM-5",
                        source_model="GLM-5",
                        output_model="reference-audit-GLM-5",
                        delay=0,
                        delay_after_request=0,
                        concurrency=1,
                        batch_char_limit=None,
                        dry_run=False,
                        skip_existing=True,
                        api_key="key",
                    )
                )

            self.assertEqual(initial_stats.parts_processed, 1)
            self.assertEqual(initial_stats.parts_skipped, 0)
            self.assertEqual(send_mock.await_count, 1)

            skipped_stats = asyncio.run(
                process_files_async(
                    input_paths=[root],
                    prompt_file=prompt_file,
                    model="GLM-5",
                    source_model="GLM-5",
                    output_model="reference-audit-GLM-5",
                    delay=0,
                    delay_after_request=0,
                    concurrency=1,
                    batch_char_limit=None,
                    dry_run=False,
                    skip_existing=True,
                    api_key="key",
                )
            )
            self.assertEqual(skipped_stats.parts_skipped, 1)
            self.assertEqual(skipped_stats.parts_processed, 0)

            audit_path = llm_output_path_for_reference_audit(
                part_file, "reference-audit-GLM-5"
            )
            malformed = json.loads(audit_path.read_text(encoding="utf-8"))
            malformed["results"][0].pop("request")
            audit_path.write_text(json.dumps(malformed), encoding="utf-8")
            manifest_path = resume_manifest_path(audit_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["output_sha256"] = sha256_file(audit_path)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            malformed_stats = asyncio.run(
                process_files_async(
                    input_paths=[root],
                    prompt_file=prompt_file,
                    model="GLM-5",
                    source_model="GLM-5",
                    output_model="reference-audit-GLM-5",
                    delay=0,
                    delay_after_request=0,
                    concurrency=1,
                    batch_char_limit=None,
                    dry_run=True,
                    skip_existing=True,
                )
            )
            self.assertEqual(malformed_stats.parts_skipped, 0)

            send_mock = AsyncMock(return_value=completion)
            with (
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client",
                    return_value=object(),
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.send_llm_request",
                    new=send_mock,
                ),
            ):
                forced_stats = asyncio.run(
                    process_files_async(
                        input_paths=[root],
                        prompt_file=prompt_file,
                        model="GLM-5",
                        source_model="GLM-5",
                        output_model="reference-audit-GLM-5",
                        delay=0,
                        delay_after_request=0,
                        concurrency=1,
                        batch_char_limit=None,
                        dry_run=False,
                        skip_existing=False,
                        api_key="key",
                    )
                )

            self.assertEqual(forced_stats.parts_processed, 1)
            self.assertEqual(forced_stats.parts_skipped, 0)
            self.assertEqual(send_mock.await_count, 1)

            rewritten = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(rewritten["source_model"], "GLM-5")
            self.assertEqual(rewritten["api_model"], "GLM-5")
            self.assertEqual(rewritten["total_statements"], 1)
            self.assertEqual(rewritten["attempted_statements"], 1)
            self.assertEqual(rewritten["success_count"], 1)
            self.assertEqual(rewritten["error_count"], 0)
            self.assertEqual(rewritten["results"][0]["statement_index"], 0)
            self.assertEqual(rewritten["results"][0]["response"], [])
            self.assertEqual(rewritten["results"][0]["audited_references"], [])
            self.assertEqual(rewritten["results"][0]["usage"]["total_tokens"], 2)

    def test_source_change_during_audit_retains_job_creation_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, part_file, prompt_file = self._setup_part_tree(root)
            self._write_single_statement_payload(part_file)
            consumed_bytes = part_file.read_bytes()
            changed_bytes = json.dumps(
                {
                    "source_file": "dummy.md",
                    "response": [
                        {"type": "Remark", "statement": "Changed statement."},
                        {"type": "Lemma", "statement": "New statement."},
                    ],
                }
            ).encode("utf-8")
            completion = {
                "model": "GLM-5",
                "choices": [{"finish_reason": "stop", "message": {"content": "[]"}}],
            }

            async def change_source_during_request(*_args) -> dict:
                part_file.write_bytes(changed_bytes)
                return completion

            with (
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client",
                    return_value=object(),
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.send_llm_request",
                    new=change_source_during_request,
                ),
            ):
                initial_stats = asyncio.run(
                    process_files_async(
                        input_paths=[root],
                        prompt_file=prompt_file,
                        model="GLM-5",
                        source_model="GLM-5",
                        output_model="reference-audit-GLM-5",
                        delay=0,
                        delay_after_request=0,
                        concurrency=1,
                        batch_char_limit=None,
                        api_key="key",
                    )
                )

            self.assertEqual(initial_stats.parts_processed, 1)
            audit_path = llm_output_path_for_reference_audit(
                part_file, "reference-audit-GLM-5"
            )
            manifest = json.loads(
                resume_manifest_path(audit_path).read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["source_sha256"], hashlib.sha256(consumed_bytes).hexdigest()
            )
            self.assertNotEqual(
                manifest["source_sha256"], hashlib.sha256(changed_bytes).hexdigest()
            )

            rerun_stats = asyncio.run(
                process_files_async(
                    input_paths=[root],
                    prompt_file=prompt_file,
                    model="GLM-5",
                    source_model="GLM-5",
                    output_model="reference-audit-GLM-5",
                    delay=0,
                    delay_after_request=0,
                    concurrency=1,
                    batch_char_limit=None,
                    dry_run=True,
                )
            )
            self.assertEqual(rerun_stats.parts_skipped, 0)

    def test_resume_requires_exact_valid_source_statement_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, part_file, prompt_file = self._setup_part_tree(root)
            part_file.write_text(
                json.dumps(
                    {
                        "source_file": "dummy.md",
                        "response": [
                            {"type": "Remark", "statement": "First statement."},
                            {"type": "Remark", "statement": None, "proof": None},
                            {"type": "Lemma", "statement": "Third statement."},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            completion = {
                "model": "GLM-5",
                "choices": [{"finish_reason": "stop", "message": {"content": "[]"}}],
            }
            with (
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client",
                    return_value=object(),
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.send_llm_request",
                    new=AsyncMock(return_value=completion),
                ),
            ):
                asyncio.run(
                    process_files_async(
                        input_paths=[root],
                        prompt_file=prompt_file,
                        model="GLM-5",
                        source_model="GLM-5",
                        output_model="reference-audit-GLM-5",
                        delay=0,
                        delay_after_request=0,
                        concurrency=1,
                        batch_char_limit=None,
                        api_key="key",
                    )
                )

            audit_path = llm_output_path_for_reference_audit(
                part_file, "reference-audit-GLM-5"
            )
            manifest_path = resume_manifest_path(audit_path)
            valid_report = json.loads(audit_path.read_text(encoding="utf-8"))
            valid_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            for indices, expected_skipped in (
                ([-1, 2], 0),
                ([0, 3], 0),
                ([0, 1], 0),
                ([0, 2], 1),
            ):
                with self.subTest(indices=indices):
                    report = json.loads(json.dumps(valid_report))
                    for result, statement_index in zip(
                        report["results"], indices, strict=True
                    ):
                        result["statement_index"] = statement_index
                    audit_path.write_text(json.dumps(report), encoding="utf-8")
                    manifest = json.loads(json.dumps(valid_manifest))
                    manifest["output_sha256"] = hashlib.sha256(
                        audit_path.read_bytes()
                    ).hexdigest()
                    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

                    stats = asyncio.run(
                        process_files_async(
                            input_paths=[root],
                            prompt_file=prompt_file,
                            model="GLM-5",
                            source_model="GLM-5",
                            output_model="reference-audit-GLM-5",
                            delay=0,
                            delay_after_request=0,
                            concurrency=1,
                            batch_char_limit=None,
                            dry_run=True,
                        )
                    )
                    self.assertEqual(stats.parts_skipped, expected_skipped)

    def test_process_files_async_requires_api_key_for_pending_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, part_file, prompt_file = self._setup_part_tree(root)
            self._write_single_statement_payload(part_file)

            with patch(
                "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client"
            ) as get_client_mock:
                with self.assertRaisesRegex(
                    ValueError,
                    "A LiteLLM API key is required for reference audit requests.",
                ):
                    asyncio.run(
                        process_files_async(
                            input_paths=[root],
                            prompt_file=prompt_file,
                            model="GLM-5",
                            source_model="GLM-5",
                            output_model="reference-audit-GLM-5",
                            delay=0,
                            delay_after_request=0,
                            concurrency=1,
                            batch_char_limit=None,
                            dry_run=False,
                            skip_existing=True,
                        )
                    )

            get_client_mock.assert_not_called()

    def test_parse_reference_response_rejects_malformed_completion_envelopes(
        self,
    ) -> None:
        cases = {
            "missing_choices": {},
            "empty_choices": {"choices": []},
            "missing_message_content": {"choices": [{"message": {}}]},
            "non_string_message_content": {
                "choices": [{"message": {"content": {"text": "[]"}}}]
            },
        }

        for name, completion in cases.items():
            with self.subTest(name=name):
                response, normalized, error = parse_reference_response(
                    "paper_part_001.json", completion
                )

                self.assertIsNone(response)
                self.assertIsNone(normalized)
                self.assertEqual(
                    error,
                    "Could not extract completion message content",
                )

    def test_process_files_async_batches_multiple_statements_by_character_limit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, part_file, prompt_file = self._setup_part_tree(root)
            payload = {
                "source_file": "dummy.md",
                "response": [
                    {
                        "type": "Remark",
                        "author_label": "1.1",
                        "system_number": "1.1",
                        "statement": "A" * 80,
                        "proof": None,
                        "references": [],
                    },
                    {
                        "type": "Lemma",
                        "author_label": "1.2",
                        "system_number": "1.2",
                        "statement": "B" * 80,
                        "proof": None,
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "1.3",
                        "system_number": "1.3",
                        "statement": "C" * 120,
                        "proof": None,
                        "references": [],
                    },
                ],
            }
            part_file.write_text(json.dumps(payload), encoding="utf-8")

            first_batch_completion = {
                "model": "GLM-5",
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 9,
                    "total_tokens": 21,
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                [
                                    {
                                        "statement_index": 0,
                                        "references": [
                                            {
                                                "raw": "Assumption 1.0",
                                                "kind": "absolute",
                                                "target": "1.0",
                                            }
                                        ],
                                    },
                                    {
                                        "statement_index": 1,
                                        "references": [
                                            {
                                                "raw": "Lemma 0.9",
                                                "kind": "absolute",
                                                "target": "0.9",
                                            }
                                        ],
                                    },
                                ]
                            )
                        },
                    }
                ],
            }
            second_batch_completion = {
                "model": "GLM-5",
                "usage": {
                    "prompt_tokens": 6,
                    "completion_tokens": 4,
                    "total_tokens": 10,
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                [
                                    {
                                        "statement_index": 2,
                                        "references": [
                                            {
                                                "raw": "Theorem 0.8",
                                                "kind": "absolute",
                                                "target": "0.8",
                                            }
                                        ],
                                    }
                                ]
                            )
                        },
                    }
                ],
            }

            send_mock = AsyncMock(
                side_effect=[first_batch_completion, second_batch_completion]
            )
            with (
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client",
                    return_value=object(),
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.send_llm_request",
                    new=send_mock,
                ),
            ):
                stats = asyncio.run(
                    process_files_async(
                        input_paths=[root],
                        prompt_file=prompt_file,
                        model="GLM-5",
                        source_model="GLM-5",
                        output_model="reference-audit-GLM-5",
                        delay=0,
                        delay_after_request=0,
                        concurrency=1,
                        batch_char_limit=700,
                        dry_run=False,
                        skip_existing=True,
                        api_key="key",
                    )
                )

            self.assertEqual(stats.parts_processed, 1)
            self.assertEqual(stats.parts_errors, 0)
            self.assertEqual(stats.request_batches_total, 2)
            self.assertEqual(stats.statements_total, 3)
            self.assertEqual(stats.statements_succeeded, 3)
            self.assertEqual(send_mock.await_count, 2)

            first_request = json.loads(send_mock.await_args_list[0].args[1])
            second_request = json.loads(send_mock.await_args_list[1].args[1])
            self.assertEqual(
                [item["statement_index"] for item in first_request["statements"]],
                [0, 1],
            )
            self.assertEqual(
                [item["statement_index"] for item in second_request["statements"]], [2]
            )

            first_prompt = send_mock.await_args_list[0].args[2]
            self.assertIn('JSON object with a "statements" array', first_prompt)

            audit_path = llm_output_path_for_reference_audit(
                part_file, "reference-audit-GLM-5"
            )
            written = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(
                [item["statement_index"] for item in written["results"]], [0, 1, 2]
            )
            self.assertEqual(
                written["results"][0]["audited_references"][0]["target"], "1.0"
            )
            self.assertEqual(
                written["results"][1]["audited_references"][0]["target"], "0.9"
            )
            self.assertEqual(
                written["results"][2]["audited_references"][0]["target"], "0.8"
            )

    def test_process_files_async_rejects_invalid_batch_result_before_write(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, part_file, prompt_file = self._setup_part_tree(root)
            self._write_single_statement_payload(part_file)

            async def fake_run_llm_jobs(items, worker, **kwargs):
                return [
                    LLMJobResult(
                        item=items[0],
                        value={"not": "a list"},
                        error=None,
                    )
                ]

            with (
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.get_client",
                    return_value=object(),
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit.run_llm_jobs",
                    new=fake_run_llm_jobs,
                ),
            ):
                with self.assertRaisesRegex(
                    TypeError,
                    r"Statement batch job for .* returned dict, expected list\[dict\].*batch_size=1",
                ):
                    asyncio.run(
                        process_files_async(
                            input_paths=[root],
                            prompt_file=prompt_file,
                            model="GLM-5",
                            source_model="GLM-5",
                            output_model="reference-audit-GLM-5",
                            delay=0,
                            delay_after_request=0,
                            concurrency=1,
                            batch_char_limit=None,
                            dry_run=False,
                            skip_existing=True,
                            api_key="key",
                        )
                    )

            audit_path = llm_output_path_for_reference_audit(
                part_file, "reference-audit-GLM-5"
            )
            self.assertFalse(audit_path.exists())

    def test_validate_statement_batch_results_rejects_malformed_routing(self) -> None:
        part_file = Path("paper_part_001.json")
        two_statement_jobs = [
            self._statement_job(source_part_path=part_file, statement_index=0),
            self._statement_job(source_part_path=part_file, statement_index=1),
        ]
        duplicate_result = {
            "source_part_path": str(part_file),
            "statement_index": 0,
            "request": {},
            "error": None,
        }
        cases = [
            {
                "name": "batch-item-not-dict",
                "batch_results": ["bad item"],
                "exception": TypeError,
                "match": r"returned str item, expected dict",
            },
            {
                "name": "unknown-source-part",
                "batch_results": [
                    {
                        "source_part_path": "unknown_part.json",
                        "statement_index": 0,
                        "request": {},
                        "error": None,
                    }
                ],
                "exception": RuntimeError,
                "match": r"routed to unknown source part .* scheduled batch source was",
            },
            {
                "name": "missing-statement-index",
                "batch_results": [
                    {"source_part_path": str(part_file), "request": {}, "error": None}
                ],
                "exception": KeyError,
                "match": r"missing statement_index",
            },
            {
                "name": "bool-statement-index-true",
                "batch_results": [
                    {
                        "source_part_path": str(part_file),
                        "statement_index": True,
                        "request": {},
                        "error": None,
                    }
                ],
                "exception": TypeError,
                "match": (
                    r"statement_index must be a non-bool int "
                    r".*scheduled batch .*paper_part_001\.json"
                ),
            },
            {
                "name": "bool-statement-index-false",
                "batch_results": [
                    {
                        "source_part_path": str(part_file),
                        "statement_index": False,
                        "request": {},
                        "error": None,
                    }
                ],
                "exception": TypeError,
                "match": (
                    r"statement_index must be a non-bool int "
                    r".*scheduled batch .*paper_part_001\.json"
                ),
            },
            {
                "name": "out-of-batch-statement-index",
                "batch_results": [
                    {
                        "source_part_path": str(part_file),
                        "statement_index": 99,
                        "request": {},
                        "error": None,
                    }
                ],
                "exception": RuntimeError,
                "match": r"not scheduled for this batch: .*#99",
            },
            {
                "name": "duplicate-scheduled-result",
                "batch_results": [dict(duplicate_result), dict(duplicate_result)],
                "exception": RuntimeError,
                "match": r"duplicated scheduled statement: .*#0",
            },
            {
                "name": "missing-scheduled-result",
                "batch_results": [duplicate_result],
                "statement_jobs": two_statement_jobs,
                "exception": RuntimeError,
                "match": r"missing scheduled statements for .*#1",
            },
        ]

        for case in cases:
            with self.subTest(case["name"]):
                with self.assertRaisesRegex(case["exception"], case["match"]):
                    self._validate_batch_results(
                        case["batch_results"],
                        statement_jobs=case.get("statement_jobs"),
                    )


if __name__ == "__main__":
    unittest.main()
