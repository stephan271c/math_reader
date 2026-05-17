from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from doc_processing.llm_io.model_paths import llm_output_path_for_split
from doc_processing.research_pipeline.s04_llm_inference.run_llm_inference import (
    process_files_async,
)


class OpenRouterInferenceTests(unittest.TestCase):
    def _setup_split_tree(self, root: Path) -> tuple[Path, Path]:
        paper_id = "1234.56789"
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
    ) -> tuple[int, int, int]:
        with (
            patch(
                "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.get_client",
                return_value=object(),
            ),
            patch(
                "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.send_llm_request",
                new=AsyncMock(return_value=completion),
            ),
        ):
            return asyncio.run(
                process_files_async(
                    input_paths=[root],
                    prompt_file=prompt_file,
                    model=model,
                    delay=0,
                    delay_after_request=0,
                    concurrency=1,
                )
            )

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

    def test_process_files_async_normalizes_equation_ids_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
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
                                        "equation_ids": ["(1.1)"],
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
                model="openrouter/owl-alpha",
            )

            self.assertEqual((processed, skipped, errors), (1, 0, 0))
            output_path = llm_output_path_for_split(split_file, "openrouter/owl-alpha")
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(written["response"][0]["equations"], ["(1.1)"])
            self.assertNotIn("equation_ids", written["response"][0])

    def test_process_files_async_normalizes_statement_type_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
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
                        "message": {
                            "content": json.dumps(
                                [
                                    {
                                        "type": "prop",
                                        "author_label": "1.1",
                                        "system_number": "1.1",
                                        "inferred": False,
                                        "statement": "A proposition.",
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
                model="openrouter/owl-alpha",
            )

            self.assertEqual((processed, skipped, errors), (1, 0, 0))
            output_path = llm_output_path_for_split(split_file, "openrouter/owl-alpha")
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(written["response"][0]["type"], "Proposition")

    def test_process_files_async_unwraps_statement_response_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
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
                        "message": {
                            "content": json.dumps(
                                {
                                    "statements": [
                                        {
                                            "type": "Lemma",
                                            "author_label": "1.1",
                                            "system_number": "1.1",
                                            "inferred": False,
                                            "statement": "A lemma.",
                                            "proof": None,
                                            "equations": [],
                                            "references": [],
                                        }
                                    ]
                                }
                            )
                        },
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
            output_path = llm_output_path_for_split(split_file, "openrouter/owl-alpha")
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(written["response"][0]["type"], "Lemma")

    def test_process_files_async_skips_equation_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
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
                        "message": {
                            "content": json.dumps(
                                [
                                    {
                                        "type": "Equation",
                                        "author_label": "(1)",
                                        "system_number": "(1)",
                                        "inferred": False,
                                        "statement": "x = y.",
                                        "proof": None,
                                        "equations": ["(1)"],
                                        "references": [],
                                    },
                                    {
                                        "type": "Lemma",
                                        "author_label": "1.1",
                                        "system_number": "1.1",
                                        "inferred": False,
                                        "statement": "A lemma.",
                                        "proof": None,
                                        "equations": [],
                                        "references": [],
                                    },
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
                model="openrouter/owl-alpha",
            )

            self.assertEqual((processed, skipped, errors), (1, 0, 0))
            output_path = llm_output_path_for_split(split_file, "openrouter/owl-alpha")
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(len(written["response"]), 1)
            self.assertEqual(written["response"][0]["type"], "Lemma")

    def test_process_files_async_rejects_invalid_statement_shape(self) -> None:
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

            self.assertEqual((processed, skipped, errors), (0, 0, 1))
            output_path = llm_output_path_for_split(split_file, "GLM-5")
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
