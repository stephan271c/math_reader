import json
import tempfile
import unittest
from pathlib import Path

from scripts.pipeline.s05_postprocess.parse_llm_response_json import process_file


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


if __name__ == "__main__":
    unittest.main()
