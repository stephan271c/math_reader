import json
import tempfile
import unittest
from pathlib import Path

from backend.research_pipeline.s05_postprocess.parse_llm_response_json import process_file


class ParseJsonTests(unittest.TestCase):
    def test_process_file_preserves_metadata_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "input.json"
            payload = {
                "source_file": "dummy.md",
                "model": "dummy-model",
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                "finish_reason": "stop",
                "reasoning": [],
                "response": '[{"type":"Theorem","statement":"A result.","proof":null}]',
            }
            input_path.write_text(json.dumps(payload), encoding="utf-8")

            output = process_file(input_path)
            self.assertEqual(output["usage"]["total_tokens"], 30)
            self.assertEqual(output["finish_reason"], "stop")
            self.assertEqual(output["raw_response_chars"], len(payload["response"]))
            self.assertIsInstance(output["response"], list)
            self.assertEqual(output["response"][0]["type"], "Theorem")

    def test_process_file_handles_openrouter_raw_completion_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "input.json"
            payload = {
                "source_file": "dummy.md",
                "raw_completion": {
                    "model": "openrouter/model-x",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "reasoning_content": "reasoning text",
                                "content": '[{"type":"Theorem","statement":"A theorem."}]',
                            },
                        }
                    ],
                },
            }
            input_path.write_text(json.dumps(payload), encoding="utf-8")

            output = process_file(input_path)
            self.assertEqual(output["model"], "openrouter/model-x")
            self.assertEqual(output["usage"]["total_tokens"], 30)
            self.assertEqual(output["finish_reason"], "stop")
            self.assertGreater(output["raw_response_chars"], 0)
            self.assertEqual(output["response"][0]["type"], "Theorem")

    def test_process_file_handles_nvidia_output_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "input.json"
            payload = {
                "source_file": "dummy.md",
                "model": "z-ai/glm5",
                "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
                "reasoning": "thinking text",
                "output": '[{"type":"Definition","statement":"A definition."}]',
            }
            input_path.write_text(json.dumps(payload), encoding="utf-8")

            output = process_file(input_path)
            self.assertEqual(output["model"], "z-ai/glm5")
            self.assertEqual(output["usage"]["total_tokens"], 10)
            self.assertGreater(output["raw_response_chars"], 0)
            self.assertEqual(output["response"][0]["type"], "Definition")


if __name__ == "__main__":
    unittest.main()
