from __future__ import annotations

from importlib.metadata import version
import inspect
import json

import pytest
import requests

from glmocr.config import OCRApiConfig
from glmocr.ocr_client import OCRClient


class _SdkResponse:
    def __init__(
        self,
        *,
        status_code: int,
        payload: object,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self) -> object:
        return self._payload


class _SdkSession:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def post(self, *args: object, **kwargs: object) -> _SdkResponse:
        self.calls.append((args, kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, _SdkResponse)
        return outcome


def _client(*, request_timeout: int = 47, retry_max_attempts: int = 0) -> OCRClient:
    return OCRClient(
        OCRApiConfig(
            api_host="ocr.internal",
            api_port=9012,
            api_path="/v1/chat/completions",
            model="glm-ocr",
            request_timeout=request_timeout,
            retry_max_attempts=retry_max_attempts,
            retry_jitter_ratio=0.0,
        )
    )


def test_installed_glm_sdk_openai_transport_constructs_and_adapts_response() -> None:
    client = _client()
    session = _SdkSession(
        [
            _SdkResponse(
                status_code=200,
                payload={
                    "id": "network-free-contract",
                    "choices": [{"message": {"content": "  parsed output  "}}],
                },
            )
        ]
    )
    client._session = session  # type: ignore[assignment]
    request = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "read this page"}],
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.0,
    }

    adapted, status = client.process(request)

    assert status == 200
    assert adapted == {"choices": [{"message": {"content": "parsed output"}}]}
    assert request["model"] == "glm-ocr"
    [(args, kwargs)] = session.calls
    assert args[0] == "http://ocr.internal:9012/v1/chat/completions"
    assert json.loads(str(kwargs["data"])) == request
    assert kwargs["headers"] == {"Content-Type": "application/json"}
    assert kwargs["timeout"] == 47
    assert kwargs["verify"] is False


@pytest.mark.parametrize(
    ("outcome", "expected_status", "expected_error"),
    [
        (
            _SdkResponse(
                status_code=400,
                payload={"error": "private provider detail"},
                text="bounded bad request",
            ),
            400,
            {
                "error": "API request failed",
                "status_code": 400,
                "response": "bounded bad request",
            },
        ),
        (
            requests.Timeout("provider timed out"),
            500,
            {"error": "Error during recognition: provider timed out"},
        ),
        (
            _SdkResponse(status_code=200, payload={"unexpected": "shape"}),
            500,
            {"error": "Invalid OpenAI API response format: 'choices'"},
        ),
    ],
)
def test_installed_glm_sdk_adapts_http_timeout_and_shape_failures(
    outcome: object,
    expected_status: int,
    expected_error: dict[str, object],
) -> None:
    client = _client()
    client._session = _SdkSession([outcome])  # type: ignore[assignment]

    adapted, status = client.process(
        {"messages": [{"role": "user", "content": "hello"}]}
    )

    assert status == expected_status
    assert adapted == expected_error


def test_installed_glm_sdk_version_and_boundary_signatures_are_reviewed() -> None:
    assert version("glmocr") == "0.1.5"
    constructor = inspect.signature(OCRClient)
    process = inspect.signature(OCRClient.process)
    assert tuple(constructor.parameters) == ("config",)
    assert tuple(process.parameters) == ("self", "request_data")
    assert OCRApiConfig().api_path == "/v1/chat/completions"
    assert OCRApiConfig().connect_timeout == 30
    assert OCRApiConfig().request_timeout == 120
