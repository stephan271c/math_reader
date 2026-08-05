"""Validate and normalize serialized LLM response payloads.

The canonical stored shape is a JSON object with ``response`` as a list plus
provider metadata fields. Raw provider completions are accepted only through
``{"raw_completion": ...}``, so callers cannot accidentally persist SDK shapes
as normalized artifacts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

_MISSING = object()


class ProviderJsonProvenance(StrEnum):
    """How a JSON value was recovered from one complete provider message."""

    WHOLE_RESPONSE = "whole_response"
    SUPPORTED_FENCE = "supported_fence"
    REPAIRED_RESPONSE = "repaired_response"
    REPAIRED_FENCE = "repaired_fence"
    INNER_CANDIDATE = "inner_candidate"


class ProviderJsonParseFailure(StrEnum):
    NO_CONTENT = "no_content"
    MALFORMED_JSON = "malformed_json"


@dataclass(frozen=True, slots=True)
class ParsedProviderJson:
    """Parsed provider JSON that retains whether surrounding output was valid."""

    value: Any
    provenance: ProviderJsonProvenance
    raw_response_chars: int

    @property
    def top_level_type(self) -> str:
        return _json_type_name(self.value)


class ProviderJsonParseError(ValueError):
    """Provider message content could not produce a complete JSON document."""

    def __init__(
        self,
        message: str,
        *,
        reason: ProviderJsonParseFailure,
        raw_response_chars: int | None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.raw_response_chars = raw_response_chars


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "number"
    return type(value).__name__


def fix_invalid_escapes(text: str) -> str:
    """Repair common model-produced JSON escapes before strict parsing."""

    def replace_match(match: re.Match[str]) -> str:
        char = match.group(1)
        if char in '"\\/bfnrtu':
            return match.group(0)
        return "\\\\" + char

    return re.sub(r"\\(.)", replace_match, text)


def extract_json_from_text(text: str) -> str | None:
    """Extract a valid JSON string from plain text or markdown-fenced output."""
    if not text:
        return None

    text = text.strip()

    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        try:
            fixed = fix_invalid_escapes(text)
            json.loads(fixed)
            return fixed
        except json.JSONDecodeError:
            pass

    json_block_pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
    matches = re.findall(json_block_pattern, text, re.DOTALL | re.IGNORECASE)
    for match in matches:
        candidate = match.strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            try:
                fixed = fix_invalid_escapes(candidate)
                json.loads(fixed)
                return fixed
            except json.JSONDecodeError:
                continue

    array_match = re.search(r"\[.*\]", text, re.DOTALL)
    object_match = re.search(r"\{.*\}", text, re.DOTALL)

    for match in (array_match, object_match):
        if match is None:
            continue
        candidate = match.group(0)
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue

    for start_char, end_char in [("[", "]"), ("{", "}")]:
        start_idx = text.find(start_char)
        if start_idx == -1:
            continue

        depth = 0
        in_string = False
        escape_next = False
        result: list[str] = []
        for char in text[start_idx:]:
            if escape_next:
                result.append(char)
                escape_next = False
                continue

            if char == "\\" and in_string:
                escape_next = True
                result.append(char)
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                result.append(char)
                continue

            if not in_string:
                if char == start_char:
                    depth += 1
                elif char == end_char:
                    depth -= 1

            result.append(char)

            if not in_string and depth == 0:
                candidate = "".join(result)
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    break

    try:
        fixed_text = fix_invalid_escapes(text)
        if fixed_text != text:
            matches = re.findall(
                json_block_pattern, fixed_text, re.DOTALL | re.IGNORECASE
            )
            for match in matches:
                candidate = match.strip()
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    continue
            array_match = re.search(r"\[.*\]", fixed_text, re.DOTALL)
            if array_match:
                candidate = array_match.group(0)
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    pass
    except Exception:
        pass

    return None


def _message_content_to_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None

    chunks: list[str] = []
    for item in content:
        if isinstance(item, str):
            chunks.append(item)
            continue
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if isinstance(text, str):
            chunks.append(text)
            continue
        nested_content = item.get("content")
        if isinstance(nested_content, str):
            chunks.append(nested_content)

    if not chunks:
        return None
    return "\n".join(chunks)


def _coerce_reasoning(reasoning: Any) -> list[Any]:
    if isinstance(reasoning, list):
        return reasoning
    if isinstance(reasoning, str) and reasoning.strip():
        return [
            {
                "format": "unknown",
                "index": 0,
                "type": "reasoning.text",
                "text": reasoning,
            }
        ]
    return []


def _first_provider_completion_choice(completion: dict[str, Any]) -> dict[str, Any]:
    choices = completion.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}


def _response_data_from_parsed_json(parsed: Any) -> list[Any]:
    """Return the canonical response list and reject known legacy wrappers."""

    if isinstance(parsed, list):
        return parsed
    if not isinstance(parsed, dict):
        raise ValueError("Extracted response JSON is not an array or response object")
    legacy_keys = sorted({"statements", "results"} & set(parsed))
    if legacy_keys:
        raise ValueError(
            "Extracted response object uses legacy wrapper key(s) "
            f"{legacy_keys}; expected 'response'"
        )
    if "response" not in parsed:
        raise ValueError("Extracted response object does not contain 'response'")
    response = parsed.get("response")
    if not isinstance(response, list):
        raise ValueError("Extracted response object field 'response' is not a list")
    return response


def _parse_response_json(raw_text: str) -> list[Any]:
    extracted_json = extract_json_from_text(raw_text)
    if extracted_json is None:
        raise ValueError("Could not extract valid JSON from response text")
    return _response_data_from_parsed_json(json.loads(extracted_json))


def extract_response_text(payload: dict[str, Any]) -> str | None:
    """Extract message text from a live provider completion object."""
    if not isinstance(payload, dict):
        return None
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return None
    return _message_content_to_text(message.get("content"))


def _parse_json_candidate(candidate: str) -> tuple[Any, bool]:
    try:
        return json.loads(candidate), False
    except json.JSONDecodeError:
        return json.loads(fix_invalid_escapes(candidate)), True


def parse_provider_completion_json(
    completion: dict[str, Any],
) -> ParsedProviderJson:
    """Parse provider JSON without losing whole-message versus salvage provenance."""

    if not isinstance(completion, dict):
        raise ProviderJsonParseError(
            "'raw_completion' must be a provider completion object",
            reason=ProviderJsonParseFailure.NO_CONTENT,
            raw_response_chars=None,
        )

    raw_response_text = extract_response_text(completion)
    if not isinstance(raw_response_text, str):
        raise ProviderJsonParseError(
            "Could not extract completion message content",
            reason=ProviderJsonParseFailure.NO_CONTENT,
            raw_response_chars=None,
        )

    raw_response_chars = len(raw_response_text)
    stripped = raw_response_text.strip()
    if not stripped:
        raise ProviderJsonParseError(
            "Completion message content is blank",
            reason=ProviderJsonParseFailure.NO_CONTENT,
            raw_response_chars=raw_response_chars,
        )

    try:
        value, repaired = _parse_json_candidate(stripped)
    except json.JSONDecodeError:
        pass
    else:
        return ParsedProviderJson(
            value=value,
            provenance=(
                ProviderJsonProvenance.REPAIRED_RESPONSE
                if repaired
                else ProviderJsonProvenance.WHOLE_RESPONSE
            ),
            raw_response_chars=raw_response_chars,
        )

    fence_match = re.fullmatch(
        r"```(?:json)?\s*\n?(.*?)\n?```",
        stripped,
        re.DOTALL | re.IGNORECASE,
    )
    if fence_match is not None:
        candidate = fence_match.group(1).strip()
        try:
            value, repaired = _parse_json_candidate(candidate)
        except json.JSONDecodeError:
            pass
        else:
            return ParsedProviderJson(
                value=value,
                provenance=(
                    ProviderJsonProvenance.REPAIRED_FENCE
                    if repaired
                    else ProviderJsonProvenance.SUPPORTED_FENCE
                ),
                raw_response_chars=raw_response_chars,
            )

    extracted_json = extract_json_from_text(stripped)
    if extracted_json is not None:
        return ParsedProviderJson(
            value=json.loads(extracted_json),
            provenance=ProviderJsonProvenance.INNER_CANDIDATE,
            raw_response_chars=raw_response_chars,
        )

    raise ProviderJsonParseError(
        "Could not extract valid JSON from response text",
        reason=ProviderJsonParseFailure.MALFORMED_JSON,
        raw_response_chars=raw_response_chars,
    )


def parse_provider_completion_payload(
    completion: dict[str, Any],
    *,
    parsed_json: ParsedProviderJson | None = None,
) -> dict[str, Any]:
    """Parse a provider completion into metadata plus parsed response payload."""
    parsed_json = parsed_json or parse_provider_completion_json(completion)

    first_choice = _first_provider_completion_choice(completion)
    raw_message = first_choice.get("message")
    message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}

    raw_model = completion.get("model")
    model = raw_model if isinstance(raw_model, str) else ""
    usage = completion.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    raw_finish_reason = first_choice.get("finish_reason")
    finish_reason = raw_finish_reason if isinstance(raw_finish_reason, str) else None
    reasoning = _coerce_reasoning(message.get("reasoning_content"))

    return {
        "model": model,
        "usage": usage,
        "finish_reason": finish_reason,
        "reasoning": reasoning,
        "raw_response_chars": parsed_json.raw_response_chars,
        "response": parsed_json.value,
    }


def parse_response_entries(value: Any) -> list[dict[str, Any]]:
    """Return object entries from a canonical ``response`` list."""
    if isinstance(value, list):
        response = value

    elif isinstance(value, dict):
        legacy_keys = sorted({"output", "statements", "results"} & set(value))
        if legacy_keys:
            raise ValueError(f"Legacy payload key(s) {legacy_keys} are not accepted")
        response = value.get("response")
        if isinstance(response, list):
            pass
        elif isinstance(response, str):
            raise ValueError("Canonical response must be a list, not a string")
        elif isinstance(value.get("choices"), list):
            raise ValueError("Raw provider completions are not normalized artifacts")
        else:
            raise ValueError("Canonical payload must contain a 'response' list")
    else:
        raise ValueError(
            f"Canonical response is not a list or payload object: {type(value).__name__}"
        )

    entries: list[dict[str, Any]] = []
    for index, item in enumerate(response):
        if not isinstance(item, dict):
            raise ValueError(f"Response item {index} is not an object")
        entries.append(item)
    return entries


def normalize_llm_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize a canonical payload or explicit live completion into one schema."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a dictionary")

    response_data: list[Any]
    raw_completion = payload.get("raw_completion")
    if raw_completion is not None:
        source_file = payload.get("source_file", "")
        if not isinstance(source_file, str):
            source_file = str(source_file or "")

        model = payload.get("model", "")
        usage = payload.get("usage")
        finish_reason = payload.get("finish_reason")
        reasoning = payload.get("reasoning")
        raw_response_chars = payload.get("raw_response_chars", _MISSING)

        if not isinstance(raw_completion, dict):
            raise ValueError("'raw_completion' must be a provider completion object")
        completion = raw_completion

        parsed_completion = parse_provider_completion_payload(completion)
        response_data = _response_data_from_parsed_json(
            parsed_completion.get("response")
        )

        if not isinstance(model, str) or not model:
            model = parsed_completion["model"]
        if usage is None:
            usage = parsed_completion["usage"]
        if not isinstance(finish_reason, str):
            finish_reason = parsed_completion["finish_reason"]
        if reasoning in (None, [], ""):
            reasoning = parsed_completion["reasoning"]

        if not isinstance(model, str):
            model = ""
        if not isinstance(usage, dict):
            usage = {}
        if not isinstance(finish_reason, str):
            finish_reason = None
        reasoning_list = _coerce_reasoning(reasoning)

        if raw_response_chars is _MISSING:
            normalized_raw_chars = parsed_completion["raw_response_chars"]
        elif type(raw_response_chars) is int:
            normalized_raw_chars = raw_response_chars
        else:
            raise ValueError(
                "Raw completion payload field 'raw_response_chars' must be an integer"
            )
    else:
        legacy_keys = sorted({"output", "statements", "results"} & set(payload))
        if legacy_keys:
            raise ValueError(f"Legacy payload key(s) {legacy_keys} are not accepted")
        response = payload.get("response")
        if isinstance(response, list):
            response_data = response
        elif isinstance(response, str):
            raise ValueError("Canonical payload field 'response' must be a list")
        elif isinstance(response, dict):
            raise ValueError(
                "Canonical payload field 'response' must be a list, not an object"
            )
        elif isinstance(payload.get("choices"), list):
            raise ValueError(
                "Raw provider completions must be passed as {'raw_completion': ...}"
            )
        else:
            raise ValueError("Canonical payload must contain a 'response' list")

        source_file = payload.get("source_file", "")
        if not isinstance(source_file, str):
            raise ValueError("Canonical payload field 'source_file' must be a string")

        model = payload.get("model")
        if not isinstance(model, str):
            raise ValueError("Canonical payload field 'model' must be a string")

        usage = payload.get("usage", {})
        if not isinstance(usage, dict):
            raise ValueError("Canonical payload field 'usage' must be an object")

        finish_reason = payload.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise ValueError(
                "Canonical payload field 'finish_reason' must be string|null"
            )

        reasoning = payload.get("reasoning", [])
        if not isinstance(reasoning, list):
            raise ValueError("Canonical payload field 'reasoning' must be a list")
        reasoning_list = reasoning

        raw_response_chars = payload.get("raw_response_chars", _MISSING)
        if raw_response_chars is _MISSING:
            normalized_raw_chars = len(json.dumps(response_data, ensure_ascii=False))
        elif type(raw_response_chars) is int:
            normalized_raw_chars = raw_response_chars
        else:
            raise ValueError(
                "Canonical payload field 'raw_response_chars' must be an integer"
            )

    return {
        "source_file": source_file,
        "model": model,
        "usage": usage,
        "finish_reason": finish_reason,
        "reasoning": reasoning_list,
        "raw_response_chars": normalized_raw_chars,
        "response": response_data,
    }
