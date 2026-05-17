from __future__ import annotations

import json
import unittest

from doc_processing.llm_io.payloads import (
    extract_json_from_text,
    normalize_llm_payload,
    parse_response_entries,
)


class PayloadNormalizationTests(unittest.TestCase):
    def test_normalize_preserves_already_processed_response(self) -> None:
        payload = {
            "source_file": "dummy.md",
            "model": "dummy-model",
            "usage": {"total_tokens": 42},
            "finish_reason": "stop",
            "reasoning": [],
            "raw_response_chars": 12,
            "response": [{"type": "Theorem", "statement": "A result."}],
        }

        normalized = normalize_llm_payload(payload)
        self.assertEqual(normalized["source_file"], "dummy.md")
        self.assertEqual(normalized["model"], "dummy-model")
        self.assertEqual(normalized["finish_reason"], "stop")
        self.assertEqual(normalized["raw_response_chars"], 12)
        self.assertEqual(normalized["response"][0]["type"], "Theorem")

    def test_normalize_openrouter_raw_completion_shape(self) -> None:
        content = '[{"type":"Lemma","statement":"If f is smooth, then f extends."}]'
        payload = {
            "source_file": "dummy.md",
            "raw_completion": {
                "model": "openrouter/model-x",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "reasoning_content": "internal chain",
                            "content": f"```json\n{content}\n```",
                        },
                    }
                ],
            },
        }

        normalized = normalize_llm_payload(payload)
        self.assertEqual(normalized["model"], "openrouter/model-x")
        self.assertEqual(normalized["usage"]["total_tokens"], 30)
        self.assertEqual(normalized["finish_reason"], "stop")
        self.assertEqual(normalized["response"][0]["type"], "Lemma")
        self.assertEqual(
            normalized["response"][0]["statement"], "If f is smooth, then f extends."
        )
        self.assertTrue(normalized["reasoning"])

    def test_normalize_nvidia_output_shape(self) -> None:
        payload = {
            "source_file": "dummy.md",
            "model": "z-ai/glm5",
            "usage": {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7},
            "reasoning": "thinking text",
            "output": '[{"type":"Definition","statement":"A definition."}]',
        }

        normalized = normalize_llm_payload(payload)
        self.assertEqual(normalized["model"], "z-ai/glm5")
        self.assertEqual(normalized["usage"]["total_tokens"], 7)
        self.assertEqual(normalized["response"][0]["type"], "Definition")
        self.assertEqual(normalized["response"][0]["statement"], "A definition.")
        self.assertTrue(normalized["reasoning"])

    def test_extract_json_from_text_handles_invalid_escapes(self) -> None:
        raw = r'[{"type":"Definition","statement":"\alpha + \beta"}]'
        extracted = extract_json_from_text(raw)
        self.assertIsNotNone(extracted)
        parsed = json.loads(extracted)
        self.assertEqual(parsed[0]["type"], "Definition")
        self.assertIn("alpha", parsed[0]["statement"])

    def test_extract_json_from_text_returns_none_for_malformed(self) -> None:
        extracted = extract_json_from_text("not json at all")
        self.assertIsNone(extracted)

    def test_parse_response_entries_accepts_completion_dict(self) -> None:
        content = '[{"type":"Theorem","statement":"A theorem."}]'
        completion = {"choices": [{"message": {"content": content}}]}
        entries = parse_response_entries(completion)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["type"], "Theorem")

    def test_parse_response_entries_accepts_string_and_list(self) -> None:
        from_string = parse_response_entries(
            '[{"type":"Lemma","statement":"A lemma."}]'
        )
        from_list = parse_response_entries(
            [{"type": "Remark", "statement": "A remark."}]
        )
        self.assertEqual(from_string[0]["type"], "Lemma")
        self.assertEqual(from_list[0]["type"], "Remark")


if __name__ == "__main__":
    unittest.main()
