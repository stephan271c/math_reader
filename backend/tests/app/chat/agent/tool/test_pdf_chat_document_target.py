from __future__ import annotations
import pytest

from app.chat.agent.tool.errors import ModelToolInputError
from app.chat.agent.tool.document_target import (
    resolve_retrieval_document_id,
)


def test_resolve_retrieval_document_id_handles_project_and_document_scope() -> None:
    assert resolve_retrieval_document_id("project", None) is None
    assert (
        resolve_retrieval_document_id("project", "e0a5a4a8-6f71-48c8-b91d-33ac8d004733")
        is None
    )
    assert (
        resolve_retrieval_document_id(
            "document", "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


@pytest.mark.parametrize(
    ("scope", "document_id", "message"),
    [
        ("document", None, "requires document_id"),
    ],
)
def test_resolve_retrieval_document_id_rejects_invalid_scope_combinations(
    scope: str,
    document_id: str | None,
    message: str,
) -> None:
    with pytest.raises(ModelToolInputError, match=message):
        resolve_retrieval_document_id(scope, document_id)  # type: ignore[arg-type]
