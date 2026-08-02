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
        error: Exception | None = None,
    ) -> None:
        self.error = error
        self.calls: list[str] = []
        self.args: Any = None
        self.queue: str | None = None
        self.headers: dict[str, Any] | None = None
        self.task_id: str | None = None

    def __call__(
        self,
        *,
        args: Any,
        queue: str,
        headers: dict[str, Any],
        task_id: str,
    ) -> ApplyAsyncResult:
        self.calls.append("apply_async")
        self.args = args
        self.queue = queue
        self.headers = headers
        self.task_id = task_id
        if self.error is not None:
            raise self.error
        return ApplyAsyncResult(task_id)
