"""Stable Celery task identities for background corpus synchronization."""

EXTERNAL_SOURCE_DISPATCH_TASK_NAME = "external_sources.dispatch_due"
EXTERNAL_SOURCE_SYNC_TASK_NAME = "external_sources.sync"

__all__ = [
    "EXTERNAL_SOURCE_DISPATCH_TASK_NAME",
    "EXTERNAL_SOURCE_SYNC_TASK_NAME",
]
