from __future__ import annotations


import pytest

from app.chat.agent.tool.document_target import (
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)
from app.chat.context.current_pdf import CurrentPdfContext


from tests.app.chat_agent_helpers import _pdf_chat_context


def test_resolve_retrieval_document_id_handles_project_and_document_scope() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
    )

    assert resolve_retrieval_document_id(context, None, None) is None
    assert (
        resolve_retrieval_document_id(
            context, None, " e0a5a4a8-6f71-48c8-b91d-33ac8d004733 "
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )
    assert resolve_retrieval_document_id(context, "project", None) is None
    assert (
        resolve_retrieval_document_id(
            context, "document", "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


def test_resolve_retrieval_document_id_handles_current_pdf_scope() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        current_pdf=CurrentPdfContext(
            document_id=" e0a5a4a8-6f71-48c8-b91d-33ac8d004733 "
        ),
    )

    assert (
        resolve_retrieval_document_id(context, "current_pdf", None)
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


def test_resolve_statement_search_document_id_defaults_to_current_pdf() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        current_pdf=CurrentPdfContext(
            document_id=" e0a5a4a8-6f71-48c8-b91d-33ac8d004733 "
        ),
    )

    assert (
        resolve_statement_search_document_id(context, None)
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )
    assert (
        resolve_statement_search_document_id(
            context,
            " f425c6d4-84a6-4fd8-a8e0-a3bb08d1e1a0 ",
        )
        == "f425c6d4-84a6-4fd8-a8e0-a3bb08d1e1a0"
    )


@pytest.mark.parametrize(
    ("scope", "document_id", "message"),
    [
        ("current_pdf", None, "No current PDF is open"),
        ("document", None, "requires document_id"),
        (
            "project",
            "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            "cannot include document_id",
        ),
        (
            "current_pdf",
            "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            "cannot include document_id",
        ),
    ],
)
def test_resolve_retrieval_document_id_rejects_invalid_scope_combinations(
    scope: str,
    document_id: str | None,
    message: str,
) -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
    )

    with pytest.raises(ValueError, match=message):
        resolve_retrieval_document_id(context, scope, document_id)  # type: ignore[arg-type]


def test_resolve_statement_search_document_id_requires_document_without_current_pdf() -> (
    None
):
    with pytest.raises(ValueError, match="Provide document_id explicitly"):
        resolve_statement_search_document_id(
            _pdf_chat_context(
                project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            ),
            None,
        )


def test_read_file_requires_document_id_without_current_pdf() -> None:
    with pytest.raises(ValueError, match="Provide document_id explicitly"):
        resolve_read_file_document_id(
            _pdf_chat_context(
                project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            ),
            None,
        )
