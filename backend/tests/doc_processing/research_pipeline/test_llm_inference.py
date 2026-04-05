from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from doc_processing.research_pipeline.s04_llm_inference.run_llm_inference import process_single_file


class OpenRouterInferenceTests(unittest.TestCase):
    def test_process_single_file_writes_normalized_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_file = root / "1234.56789_part_001.md"
            split_file.write_text("input chunk", encoding="utf-8")
            output_path = root / "output.json"

            completion = {
                "model": "GLM-5",
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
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

            send_mock = AsyncMock(return_value=completion)
            with patch(
                "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.send_llm_request",
                new=send_mock,
            ):
                success, error = asyncio.run(
                    process_single_file(
                        client=object(),
                        split_file=split_file,
                        output_path=output_path,
                        system_prompt="system prompt",
                        model="GLM-5",
                        idx=1,
                        total=1,
                        semaphore=asyncio.Semaphore(1),
                        delay_after_request=0,
                    )
                )

            self.assertTrue(success)
            self.assertIsNone(error)
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(written["source_file"], str(split_file))
            self.assertEqual(written["usage"]["total_tokens"], 30)
            self.assertEqual(written["finish_reason"], "stop")
            self.assertEqual(written["response"][0]["type"], "Theorem")
            self.assertNotIn("raw_completion", written)

    def test_process_single_file_rejects_invalid_statement_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_file = root / "1234.56789_part_001.md"
            split_file.write_text("input chunk", encoding="utf-8")
            output_path = root / "output.json"

            completion = {
                "model": "GLM-5",
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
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

            with patch(
                "doc_processing.research_pipeline.s04_llm_inference.run_llm_inference.send_llm_request",
                new=AsyncMock(return_value=completion),
            ):
                success, error = asyncio.run(
                    process_single_file(
                        client=object(),
                        split_file=split_file,
                        output_path=output_path,
                        system_prompt="system prompt",
                        model="GLM-5",
                        idx=1,
                        total=1,
                        semaphore=asyncio.Semaphore(1),
                        delay_after_request=0,
                    )
                )

            self.assertFalse(success)
            self.assertIn("keys mismatch", error or "")
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
