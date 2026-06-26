from __future__ import annotations

import json
import unittest

import pytest

from doc_processing.llm_io.payloads import (
    extract_json_from_text,
    normalize_llm_payload,
    parse_response_entries,
    safe_provider_completion_summary,
)


class PayloadNormalizationTests(unittest.TestCase):
    def _minimal_statement(self, statement_type: str = "Theorem") -> dict:
        return {
            "type": statement_type,
            "author_label": None,
            "system_number": None,
            "inferred": False,
            "statement": "A result.",
            "proof": None,
            "equations": [],
            "references": [],
        }

    def _canonical_payload(self) -> dict:
        return {
            "source_file": "dummy.md",
            "model": "dummy-model",
            "usage": {"total_tokens": 42},
            "finish_reason": "stop",
            "reasoning": [],
            "raw_response_chars": 12,
            "response": [self._minimal_statement()],
        }

    def test_normalize_preserves_already_processed_response(self) -> None:
        payload = self._canonical_payload()

        normalized = normalize_llm_payload(payload)
        self.assertEqual(normalized["source_file"], "dummy.md")
        self.assertEqual(normalized["model"], "dummy-model")
        self.assertEqual(normalized["finish_reason"], "stop")
        self.assertEqual(normalized["raw_response_chars"], 12)
        self.assertEqual(normalized["response"][0]["type"], "Theorem")

    def test_normalize_rejects_malformed_canonical_metadata(self) -> None:
        cases = [
            ("source_file", 123, "source_file"),
            ("model", 123, "model"),
            ("usage", [], "usage"),
            ("finish_reason", {"bad": True}, "finish_reason"),
            ("reasoning", "thinking text", "reasoning"),
            ("raw_response_chars", None, "raw_response_chars"),
            ("raw_response_chars", "12", "raw_response_chars"),
            ("raw_response_chars", True, "raw_response_chars"),
        ]

        for field_name, value, message in cases:
            with self.subTest(field_name=field_name):
                payload = self._canonical_payload()
                payload[field_name] = value

                with self.assertRaisesRegex(ValueError, message):
                    normalize_llm_payload(payload)

    def test_normalize_rejects_canonical_payload_missing_model(self) -> None:
        payload = self._canonical_payload()
        del payload["model"]

        with self.assertRaisesRegex(ValueError, "model"):
            normalize_llm_payload(payload)

    def test_normalize_raw_completion_shape(self) -> None:
        statement = self._minimal_statement("Lemma")
        statement["statement"] = "If f is smooth, then f extends."
        content = json.dumps([statement])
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

    def test_normalize_raw_completion_accepts_integer_raw_response_chars(
        self,
    ) -> None:
        statement = self._minimal_statement("Lemma")
        payload = {
            "source_file": "dummy.md",
            "raw_response_chars": 123,
            "raw_completion": {
                "choices": [
                    {
                        "message": {"content": json.dumps([statement])},
                    }
                ],
            },
        }

        normalized = normalize_llm_payload(payload)

        self.assertEqual(normalized["raw_response_chars"], 123)

    def test_normalize_raw_completion_rejects_malformed_raw_response_chars(
        self,
    ) -> None:
        statement = self._minimal_statement("Lemma")
        for value in (True, False, "12", None):
            with self.subTest(value=value):
                payload = {
                    "source_file": "dummy.md",
                    "raw_response_chars": value,
                    "raw_completion": {
                        "choices": [
                            {
                                "message": {"content": json.dumps([statement])},
                            }
                        ],
                    },
                }

                with self.assertRaisesRegex(ValueError, "raw_response_chars"):
                    normalize_llm_payload(payload)

    def test_normalize_raw_completion_tolerates_malformed_provider_metadata(
        self,
    ) -> None:
        statement = self._minimal_statement("Lemma")
        payload = {
            "source_file": "dummy.md",
            "raw_completion": {
                "model": {"bad": True},
                "usage": ["bad"],
                "choices": [
                    {
                        "finish_reason": {"bad": True},
                        "message": {"content": json.dumps([statement])},
                    }
                ],
            },
        }

        normalized = normalize_llm_payload(payload)

        self.assertEqual(normalized["model"], "")
        self.assertEqual(normalized["usage"], {})
        self.assertIsNone(normalized["finish_reason"])
        self.assertEqual(normalized["response"][0]["type"], "Lemma")

    def test_normalize_rejects_legacy_output_shape(self) -> None:
        payload = {
            "source_file": "dummy.md",
            "model": "z-ai/glm5",
            "usage": {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7},
            "reasoning": "thinking text",
            "output": '[{"type":"Definition","statement":"A definition."}]',
        }

        with self.assertRaisesRegex(ValueError, "Legacy payload key"):
            normalize_llm_payload(payload)

    def test_normalize_rejects_saved_response_string(self) -> None:
        payload = {
            "source_file": "dummy.md",
            "response": json.dumps([self._minimal_statement("Definition")]),
        }

        with self.assertRaisesRegex(ValueError, "response.*list"):
            normalize_llm_payload(payload)

    def test_normalize_rejects_legacy_keys_even_with_response(self) -> None:
        payload = {
            "source_file": "dummy.md",
            "response": [self._minimal_statement()],
            "results": [],
        }

        with self.assertRaisesRegex(ValueError, "Legacy payload key"):
            normalize_llm_payload(payload)

    def test_normalize_rejects_bare_provider_completion(self) -> None:
        completion = {
            "choices": [
                {"message": {"content": json.dumps([self._minimal_statement()])}}
            ]
        }

        with self.assertRaisesRegex(ValueError, "raw_completion"):
            normalize_llm_payload(completion)

    def test_normalize_rejects_legacy_raw_completion_wrappers(self) -> None:
        completion = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"results": [self._minimal_statement("Definition")]}
                        )
                    }
                }
            ]
        }

        with self.assertRaisesRegex(ValueError, "legacy wrapper"):
            normalize_llm_payload(
                {"source_file": "dummy.md", "raw_completion": completion}
            )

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

    def test_parse_response_entries_rejects_legacy_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a list"):
            parse_response_entries(json.dumps([self._minimal_statement("Lemma")]))

        with self.assertRaisesRegex(ValueError, "Raw provider completions"):
            parse_response_entries(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps([self._minimal_statement()])
                            }
                        }
                    ]
                }
            )


@pytest.mark.parametrize(
    ("completion", "expected", "forbidden_substrings"),
    [
        pytest.param(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "abc"},
                    }
                ]
            },
            {"finish_reason": "stop", "raw_response_chars": 3},
            (),
            id="string-content",
        ),
        pytest.param(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": [{"text": "ab"}, {"text": "cd"}]},
                    }
                ]
            },
            {"finish_reason": "stop", "raw_response_chars": len("ab\ncd")},
            (),
            id="multipart-text-content",
        ),
        pytest.param(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                "a",
                                {"text": "bc"},
                                {"content": "de"},
                                {"ignored": "x"},
                            ]
                        },
                    }
                ]
            },
            {"raw_response_chars": len("a\nbc\nde")},
            (),
            id="mixed-multipart-content",
        ),
        pytest.param(None, {}, (), id="malformed-none"),
        pytest.param(["not", "a", "dict"], {}, (), id="malformed-list"),
        pytest.param({}, {}, (), id="malformed-empty-dict"),
        pytest.param({"choices": "invalid"}, {}, (), id="malformed-choices"),
        pytest.param({"choices": [None]}, {}, (), id="malformed-choice-item"),
        pytest.param(
            {
                "choices": [
                    {
                        "finish_reason": {"not": "a string"},
                        "message": {"content": "abc"},
                    }
                ]
            },
            {"raw_response_chars": 3},
            (),
            id="malformed-finish-reason",
        ),
        pytest.param(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "secret response text"},
                    }
                ]
            },
            {
                "finish_reason": "stop",
                "raw_response_chars": len("secret response text"),
            },
            ("secret response text", "message", "content"),
            id="content-redaction",
        ),
    ],
)
def test_safe_provider_completion_summary_returns_only_safe_metadata(
    completion: object,
    expected: dict[str, object],
    forbidden_substrings: tuple[str, ...],
) -> None:
    summary = safe_provider_completion_summary(completion)

    assert summary == expected
    for forbidden in forbidden_substrings:
        assert forbidden not in str(summary)
        assert forbidden not in summary


@pytest.mark.parametrize(
    ("payload", "expected_type"),
    [
        pytest.param(
            {"response": [{"type": "Theorem"}]},
            "Theorem",
            id="canonical-payload-object",
        ),
        pytest.param(
            [{"type": "Remark"}],
            "Remark",
            id="response-list",
        ),
    ],
)
def test_parse_response_entries_accepts_canonical_shapes(
    payload: object,
    expected_type: str,
) -> None:
    entries = parse_response_entries(payload)

    assert len(entries) == 1
    assert entries[0]["type"] == expected_type


if __name__ == "__main__":
    unittest.main()
