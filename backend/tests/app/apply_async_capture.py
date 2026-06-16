from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ApplyAsyncResult:
    id: str


class ApplyAsyncCapture:
    def __init__(
        self,
        *,
        result_id: str = "celery-result-id",
        error: Exception | None = None,
    ) -> None:
        self.result_id = result_id
        self.error = error
        self.calls: list[str] = []
        self.args: Any = None
        self.queue: str | None = None
        self.headers: dict[str, str] | None = None

    def __call__(
        self,
        *,
        args: Any,
        queue: str,
        headers: dict[str, str],
    ) -> ApplyAsyncResult:
        self.calls.append("apply_async")
        self.args = args
        self.queue = queue
        self.headers = headers
        if self.error is not None:
            raise self.error
        return ApplyAsyncResult(self.result_id)
