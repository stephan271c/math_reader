from __future__ import annotations

import json
import re
from typing import Any


def fix_invalid_escapes(text: str) -> str:
    """Fix invalid escape sequences in JSON text."""

    def replace_match(match: re.Match[str]) -> str:
        char = match.group(1)
        if char in '"\\/bfnrtu':
            return match.group(0)
        return "\\\\" + char

    return re.sub(r"\\(.)", replace_match, text)


def extract_json_from_text(text: str) -> str | None:
    """Extract JSON from plain text or markdown-fenced output."""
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


def _parse_response_json(raw_text: str) -> list[Any] | dict[str, Any]:
    extracted_json = extract_json_from_text(raw_text)
    if extracted_json is None:
        raise ValueError("Could not extract valid JSON from response text")
    parsed = json.loads(extracted_json)
    if not isinstance(parsed, (list, dict)):
        raise ValueError("Extracted response JSON is not an object or array")
    return parsed


def extract_response_text(payload: dict[str, Any]) -> str | None:
    """Extract best-effort response text from known payload shapes."""
    content = _message_content_to_text(payload.get("content"))
    if content:
        return content

    response = payload.get("response")
    if isinstance(response, str):
        return response

    output = payload.get("output")
    if isinstance(output, str):
        return output

    raw_completion = payload.get("raw_completion")
    completion: dict[str, Any] | None = None
    if isinstance(raw_completion, dict):
        completion = raw_completion
    elif isinstance(payload.get("choices"), list):
        completion = payload

    if completion is None:
        return None

    choices = completion.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return None
    return _message_content_to_text(message.get("content"))


def parse_response_entries(value: Any) -> list[dict[str, Any]]:
    """Parse response payload into a list of dictionary entries."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]

    if isinstance(value, str):
        extracted = extract_json_from_text(value)
        if extracted is None:
            return []
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        return []

    if isinstance(value, dict):
        response = value.get("response")
        if isinstance(response, list):
            return [item for item in response if isinstance(item, dict)]
        if isinstance(response, str):
            return parse_response_entries(response)
        text = extract_response_text(value)
        if isinstance(text, str):
            return parse_response_entries(text)

    return []


def normalize_llm_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize known LLM output payload shapes into a common schema."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a dictionary")

    source_file = payload.get("source_file", "")
    if not isinstance(source_file, str):
        source_file = str(source_file or "")

    model = payload.get("model", "")
    usage = payload.get("usage")
    finish_reason = payload.get("finish_reason")
    reasoning = payload.get("reasoning")
    raw_response_chars = payload.get("raw_response_chars")

    response_data: list[Any] | dict[str, Any]
    raw_response_text: str | None = None

    response = payload.get("response")
    if isinstance(response, (list, dict)):
        response_data = response
    elif isinstance(response, str):
        raw_response_text = response
        response_data = _parse_response_json(response)
    elif isinstance(payload.get("output"), str):
        raw_response_text = payload["output"]
        response_data = _parse_response_json(raw_response_text)
    else:
        raw_completion = payload.get("raw_completion")
        completion: dict[str, Any] | None = None
        if isinstance(raw_completion, dict):
            completion = raw_completion
        elif isinstance(payload.get("choices"), list):
            completion = payload

        if completion is None:
            raise ValueError("Input JSON does not contain a parseable response field")

        choices = completion.get("choices")
        first_choice: dict[str, Any] = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else {}
        )
        message = (
            first_choice.get("message")
            if isinstance(first_choice.get("message"), dict)
            else {}
        )

        extracted_text = _message_content_to_text(message.get("content"))
        if not isinstance(extracted_text, str):
            raise ValueError(
                "Could not extract valid JSON from completion message content"
            )
        raw_response_text = extracted_text
        response_data = _parse_response_json(extracted_text)

        if not isinstance(model, str) or not model:
            raw_model = completion.get("model")
            model = raw_model if isinstance(raw_model, str) else ""
        if usage is None:
            usage = completion.get("usage")
        if not isinstance(finish_reason, str):
            choice_finish = first_choice.get("finish_reason")
            finish_reason = choice_finish if isinstance(choice_finish, str) else None
        if reasoning in (None, [], ""):
            reasoning_content = message.get("reasoning_content")
            if isinstance(reasoning_content, str) and reasoning_content.strip():
                reasoning = reasoning_content

    if not isinstance(model, str):
        model = ""
    if not isinstance(finish_reason, str):
        finish_reason = None
    reasoning_list = _coerce_reasoning(reasoning)

    if isinstance(raw_response_chars, int):
        normalized_raw_chars = raw_response_chars
    elif isinstance(raw_response_text, str):
        normalized_raw_chars = len(raw_response_text)
    else:
        normalized_raw_chars = len(json.dumps(response_data, ensure_ascii=False))

    return {
        "source_file": source_file,
        "model": model,
        "usage": usage,
        "finish_reason": finish_reason,
        "reasoning": reasoning_list,
        "raw_response_chars": normalized_raw_chars,
        "response": response_data,
    }
