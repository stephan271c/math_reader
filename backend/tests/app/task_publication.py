"""Capture a named queue publication without binding registered worker tasks."""

from collections.abc import Callable
from typing import Any

from celery import Celery
import pytest


def patch_task_publication(
    monkeypatch: pytest.MonkeyPatch,
    task_name: str,
    publish: Callable[..., Any],
) -> None:
    original = Celery.send_task

    def send_task(self: Celery, name: str, **kwargs: Any) -> Any:
        if name == task_name:
            return publish(**kwargs)
        return original(self, name, **kwargs)

    monkeypatch.setattr(Celery, "send_task", send_task)
