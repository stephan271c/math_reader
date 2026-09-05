from datetime import UTC, datetime

import pytest
from celery import signals

from app.core.config import CeleryWorkerRole, DOCUMENT_PIPELINE_QUEUE_NAME, Settings
from app.document_pipeline.task_names import DOCUMENT_METADATA_STARTUP_TASK_NAME


@pytest.mark.parametrize(
    "role", [None, CeleryWorkerRole.DOCUMENT, CeleryWorkerRole.EXTERNAL_SOURCE]
)
def test_startup_queues_metadata_recovery_only_for_document_worker(monkeypatch, role):
    import app.celery_app as module

    calls = []
    monkeypatch.setattr(
        module, "settings", Settings(_env_file=None, celery_worker_role=role)
    )
    monkeypatch.setattr(
        module.celery_app,
        "send_task",
        lambda name, **kwargs: calls.append((name, kwargs)),
    )
    before = datetime.now(UTC)
    signals.worker_ready.send(sender=object())
    after = datetime.now(UTC)
    metadata_calls = [
        options
        for name, options in calls
        if name == DOCUMENT_METADATA_STARTUP_TASK_NAME
    ]
    if role is not CeleryWorkerRole.DOCUMENT:
        assert metadata_calls == []
        return
    (options,) = metadata_calls
    assert options["queue"] == DOCUMENT_PIPELINE_QUEUE_NAME
    (started_at,) = options["args"]
    assert before <= datetime.fromisoformat(started_at) <= after
    assert DOCUMENT_METADATA_STARTUP_TASK_NAME in module.celery_app.tasks
    assert module.celery_app.conf.task_routes[DOCUMENT_METADATA_STARTUP_TASK_NAME] == {
        "queue": DOCUMENT_PIPELINE_QUEUE_NAME
    }
