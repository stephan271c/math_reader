from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from doc_processing.research_pipeline.llm_artifacts.model_paths import (
    llm_output_path_for_split,
)
from doc_processing.research_pipeline.s04_llm_inference.run_llm_inference import (
    process_files_async,
)
from doc_processing.research_pipeline.s04_llm_inference.runner_helpers import (
    resume_manifest_path,
)


class OpenRouterInferenceTests(unittest.TestCase):
    def _setup_split_tree(self, root: Path) -> tuple[Path, Path]:
        paper_id = "2012.34567"
        split_dir = root / paper_id / "split"
        split_dir.mkdir(parents=True, exist_ok=True)
        split_file = split_dir / f"{paper_id}_part_001.md"
        split_file.write_text("input chunk", encoding="utf-8")

        prompt_file = root / "prompt.md"
        prompt_file.write_text("system prompt", encoding="utf-8")
        return split_file, prompt_file

    def _process_one_completion(
        self,
        root: Path,
        prompt_file: Path,
        completion: dict,
        *,
        model: str,
        skip_existing: bool = True,
    ) -> tuple[int, int, int]:
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_SECRET_ENCRYPTION_KEY": "invalid",
                    "LLM_RETRIES_AFTER_INITIAL": "3",
                },
            ),
            patch(
                "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.get_client",
                return_value=object(),
            ) as client_factory,
            patch(
                "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.send_llm_request",
                new=AsyncMock(return_value=completion),
            ),
        ):
            result = asyncio.run(
                process_files_async(
                    input_paths=[root],
                    prompt_file=prompt_file,
                    model=model,
                    delay=0,
                    delay_after_request=0,
                    concurrency=1,
                    skip_existing=skip_existing,
                    api_key="key",
                )
            )

            if result[0] or result[2]:
                client_factory.assert_called_once_with(
                    api_key="key", base_url=None, retries_after_initial=3
                )
            else:
                client_factory.assert_not_called()
            return result

    def test_process_files_async_writes_normalized_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_file, prompt_file = self._setup_split_tree(root)

            completion = {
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
                            "content": json.dumps(
                                [
                                    {
                                        "type": "Theorem",
                                        "author_label": "1.1",
                                        "system_number": "1.1",
                                        "inferred": False,
                                        "statement": "A theorem.",
                                        "proof": None,
                                        "equations": [],
                                        "references": [],
                                    }
                                ]
                            )
                        },
                    }
                ],
            }

            processed, skipped, errors = self._process_one_completion(
                root,
                prompt_file,
                completion,
                model="GLM-5",
            )

            self.assertEqual((processed, skipped, errors), (1, 0, 0))
            output_path = llm_output_path_for_split(split_file, "GLM-5")
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(written["source_file"], str(split_file))
            self.assertEqual(written["usage"]["total_tokens"], 30)
            self.assertEqual(written["finish_reason"], "stop")
            self.assertEqual(written["response"][0]["type"], "Theorem")
            self.assertNotIn("raw_completion", written)

    def test_process_files_async_rejects_malformed_response_table(self) -> None:
        valid = {
            "type": "Lemma",
            "author_label": "1.1",
            "system_number": "1.1",
            "inferred": False,
            "statement": "A lemma.",
            "proof": None,
            "equations": [],
            "references": [],
        }
        # These responses still violate the statement-list contract: an
        # unknown statement type, a legacy object wrapper, and an Equation row
        # that reuses the statement shape. Each must be rejected wholesale.
        rejected_cases = {
            "statement_type_alias": [{**valid, "type": "prop"}],
            "legacy_wrapper": {"statements": [valid]},
            "equation_entry": [
                {
                    **valid,
                    "type": "Equation",
                    "statement": "x = y.",
                    "equations": ["(1)"],
                },
                valid,
            ],
        }

        for case_name, response in rejected_cases.items():
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                split_file, prompt_file = self._setup_split_tree(root)
                completion = {
                    "model": "openrouter/owl-alpha",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 20,
                        "total_tokens": 30,
                    },
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": json.dumps(response)},
                        }
                    ],
                }

                processed, skipped, errors = self._process_one_completion(
                    root,
                    prompt_file,
                    completion,
                    model="openrouter/owl-alpha",
                )

                self.assertEqual((processed, skipped, errors), (0, 0, 1))
                output_path = llm_output_path_for_split(
                    split_file, "openrouter/owl-alpha"
                )
                self.assertFalse(output_path.exists())

    def test_process_files_async_admits_optional_field_defaults(self) -> None:
        valid = {
            "type": "Lemma",
            "author_label": "1.1",
            "system_number": "1.1",
            "inferred": False,
            "statement": "A lemma.",
            "proof": None,
            "equations": [],
            "references": [],
        }
        # The tolerant admission path normalizes optional fields: an unknown
        # alias key (`equation_ids`) is ignored, a null `equations` list and a
        # missing `references` list both default to []. Such rows are admitted
        # rather than rejected.
        admitted_cases = {
            "equation_ids_alias": [
                {**valid, "equation_ids": ["(1.1)"], "equations": None}
            ],
            "missing_references": [
                {key: value for key, value in valid.items() if key != "references"}
            ],
        }

        for case_name, response in admitted_cases.items():
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                split_file, prompt_file = self._setup_split_tree(root)
                completion = {
                    "model": "openrouter/owl-alpha",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 20,
                        "total_tokens": 30,
                    },
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": json.dumps(response)},
                        }
                    ],
                }

                processed, skipped, errors = self._process_one_completion(
                    root,
                    prompt_file,
                    completion,
                    model="openrouter/owl-alpha",
                )

                self.assertEqual((processed, skipped, errors), (1, 0, 0))
                output_path = llm_output_path_for_split(
                    split_file, "openrouter/owl-alpha"
                )
                normalized = json.loads(output_path.read_text(encoding="utf-8"))
                statement = normalized["response"][0]
                self.assertEqual(statement["equations"], [])
                self.assertEqual(statement["references"], [])

    def test_resume_rejects_malformed_stale_and_wrong_model_artifacts_and_force_runs(
        self,
    ) -> None:
        completion = {
            "model": "GLM-5",
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            [
                                {
                                    "type": "Theorem",
                                    "author_label": "1",
                                    "system_number": "1",
                                    "inferred": False,
                                    "statement": "A theorem.",
                                    "proof": None,
                                    "equations": [],
                                    "references": [],
                                }
                            ]
                        )
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_file, prompt_file = self._setup_split_tree(root)
            output_path = llm_output_path_for_split(split_file, "GLM-5")

            self.assertEqual(
                self._process_one_completion(
                    root, prompt_file, completion, model="GLM-5"
                ),
                (1, 0, 0),
            )
            self.assertEqual(
                self._process_one_completion(
                    root, prompt_file, completion, model="GLM-5"
                ),
                (0, 1, 0),
            )

            output_path.write_text("{", encoding="utf-8")
            self.assertEqual(
                self._process_one_completion(
                    root, prompt_file, completion, model="GLM-5"
                ),
                (1, 0, 0),
            )

            split_file.write_text("changed source", encoding="utf-8")
            self.assertEqual(
                self._process_one_completion(
                    root, prompt_file, completion, model="GLM-5"
                ),
                (1, 0, 0),
            )

            manifest_path = resume_manifest_path(output_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["identity"]["model"] = "wrong-model"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(
                self._process_one_completion(
                    root, prompt_file, completion, model="GLM-5"
                ),
                (1, 0, 0),
            )

            self.assertEqual(
                self._process_one_completion(
                    root,
                    prompt_file,
                    completion,
                    model="GLM-5",
                    skip_existing=False,
                ),
                (1, 0, 0),
            )

    def test_source_change_during_request_does_not_certify_new_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_file, prompt_file = self._setup_split_tree(root)
            consumed_bytes = b"input chunk"
            changed_bytes = b"changed during request"
            completion = {
                "model": "GLM-5",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                [
                                    {
                                        "type": "Theorem",
                                        "author_label": "1",
                                        "system_number": "1",
                                        "inferred": False,
                                        "statement": "A theorem.",
                                        "proof": None,
                                        "equations": [],
                                        "references": [],
                                    }
                                ]
                            )
                        },
                    }
                ],
            }

            async def change_source_during_request(
                _client, content: str, _system_prompt: str, _model: str
            ) -> dict:
                self.assertEqual(content, consumed_bytes.decode("utf-8"))
                split_file.write_bytes(changed_bytes)
                return completion

            with (
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.get_client",
                    return_value=object(),
                ),
                patch(
                    "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.send_llm_request",
                    new=change_source_during_request,
                ),
            ):
                result = asyncio.run(
                    process_files_async(
                        input_paths=[root],
                        prompt_file=prompt_file,
                        model="GLM-5",
                        delay=0,
                        delay_after_request=0,
                        concurrency=1,
                        api_key="key",
                    )
                )

            self.assertEqual(result, (1, 0, 0))
            output_path = llm_output_path_for_split(split_file, "GLM-5")
            manifest = json.loads(
                resume_manifest_path(output_path).read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["source_sha256"], hashlib.sha256(consumed_bytes).hexdigest()
            )
            self.assertNotEqual(
                manifest["source_sha256"], hashlib.sha256(changed_bytes).hexdigest()
            )

            dry_run_result = asyncio.run(
                process_files_async(
                    input_paths=[root],
                    prompt_file=prompt_file,
                    model="GLM-5",
                    delay=0,
                    delay_after_request=0,
                    concurrency=1,
                    dry_run=True,
                )
            )
            self.assertEqual(dry_run_result, (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
