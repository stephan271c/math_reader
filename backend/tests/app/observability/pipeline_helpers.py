from __future__ import annotations

from types import SimpleNamespace

from app.document_pipeline.publication import PARENT_REQUEST_ID_HEADER


def _request(
    *,
    task_id: str,
    retries: int,
    parent_request_id: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=task_id,
        retries=retries,
        headers={PARENT_REQUEST_ID_HEADER: parent_request_id},
    )
