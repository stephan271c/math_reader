from __future__ import annotations

from typing import Any

from fastapi import FastAPI


def service_request(
    app: FastAPI | None = None,
    *,
    checkpoint_history: object | None = None,
) -> Any:
    request_app = app or FastAPI()
    if checkpoint_history is not None:
        request_app.state.pdf_chat_checkpoint_history = checkpoint_history
    return type("Request", (), {"app": request_app})()
