from __future__ import annotations

from copy import deepcopy
from typing import Any, cast
from uuid import uuid4

import pytest

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import PdfChatContextBaseline
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.baseline import (
    ChatContextBaselineInvalidError,
    ensure_context_baseline,
    pdf_chat_context_baseline_from_metadata,
    selections_with_trusted_document_titles,
)
from app.chat.runs.current_pdf import (
    ChatCurrentPdfStateInvalidError,
    current_pdf_state_from_thread,
)
from app.projects.snapshots import ProjectDocumentSnapshot


class _FakeBaselineSession:
    def __init__(self) -> None:
        self.flush_calls = 0

    async def flush(self) -> None:
        self.flush_calls += 1


class _FakeBaselineDocumentLoader:
    def __init__(self, documents: list[ProjectDocumentSnapshot]) -> None:
        self.session = _FakeBaselineSession()
        self._documents = documents
        self.list_calls = 0

    async def list(self) -> list[ProjectDocumentSnapshot]:
        self.list_calls += 1
        return list(self._documents)


def _thread_metadata(
    thread: ChatThread,
    loader: _FakeBaselineDocumentLoader,
) -> tuple[ChatRepository, ChatThread]:
    repository = ChatRepository(cast(Any, loader.session))
    return repository, thread


def _baseline_snapshot(
    document_id: str = "doc-1",
    *,
    title: str = "Paper.pdf",
    status: str = "uploaded",
) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=document_id,
        title=title,
        status=status,
        checksum_sha256="checksum",
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )


def _snapshot_metadata(
    document_id: str = "doc-1",
    *,
    title: str = "Paper.pdf",
    status: str = "uploaded",
    checksum_sha256: str | None = "checksum",
    source_pdf_sha256: str | None = None,
    ocr_markdown_sha256: str | None = None,
    ocr_blocks_sha256: str | None = None,
) -> dict[str, object]:
    return {
        "id": document_id,
        "title": title,
        "status": status,
        "checksum_sha256": checksum_sha256,
        "source_pdf_sha256": source_pdf_sha256,
        "ocr_markdown_sha256": ocr_markdown_sha256,
        "ocr_blocks_sha256": ocr_blocks_sha256,
    }


def _valid_context_baseline_metadata() -> dict[str, object]:
    snapshot = _baseline_snapshot()
    return {
        "schemaVersion": 1,
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        "projectDocumentSnapshots": [snapshot.to_metadata()],
        "initialCurrentPdfName": "Paper.pdf",
        "initialCurrentPdfDocumentId": "doc-1",
        "initialCurrentPdfPage": {
            "document_id": "doc-1",
            "page_index": 0,
            "page_number": 1,
            "markdown_start_line": None,
            "mapping_method": None,
        },
    }


def _valid_truncated_context_baseline_metadata() -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "projectDocuments": {
            "total_count": 2,
            "rendered_count": 1,
            "truncated": True,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        "projectDocumentSnapshots": [
            _snapshot_metadata("doc-1", title="Paper.pdf"),
            _snapshot_metadata("doc-2", title="Appendix.pdf"),
        ],
        "initialCurrentPdfName": "Paper.pdf",
        "initialCurrentPdfDocumentId": "doc-1",
        "initialCurrentPdfPage": None,
    }


def _copied_valid_context_baseline_metadata() -> dict[str, Any]:
    return cast(dict[str, Any], deepcopy(_valid_context_baseline_metadata()))


def _invalid_context_baseline_metadata(
    mutation: str,
) -> dict[str, Any]:
    metadata = _copied_valid_context_baseline_metadata()
    project_documents = metadata["projectDocuments"]
    items = project_documents["items"]

    if mutation == "rendered_count_mismatch":
        project_documents["rendered_count"] = 0
    elif mutation == "rendered_count_exceeds_total":
        project_documents["total_count"] = 0
    elif mutation == "negative_total_count":
        project_documents["total_count"] = -1
    elif mutation == "negative_rendered_count":
        project_documents["rendered_count"] = -1
    elif mutation == "untruncated_fewer_rendered_than_total":
        project_documents["total_count"] = 2
        metadata["projectDocumentSnapshots"] = [
            _snapshot_metadata("doc-1", title="Paper.pdf"),
            _snapshot_metadata("doc-2", title="Appendix.pdf"),
        ]
    elif mutation == "truncated_all_documents_rendered":
        project_documents["truncated"] = True
    elif mutation == "duplicate_snapshot_ids":
        metadata["projectDocumentSnapshots"] = [
            _snapshot_metadata("doc-1", title="Paper.pdf"),
            _snapshot_metadata("doc-1", title="Paper.pdf"),
        ]
        project_documents["total_count"] = 2
        project_documents["truncated"] = True
    elif mutation == "duplicate_manifest_item_ids":
        project_documents["total_count"] = 2
        project_documents["rendered_count"] = 2
        project_documents["items"] = [items[0], {**items[0], "is_current": False}]
        metadata["projectDocumentSnapshots"] = [
            _snapshot_metadata("doc-1", title="Paper.pdf"),
            _snapshot_metadata("doc-2", title="Appendix.pdf"),
        ]
    elif mutation == "manifest_item_missing_from_snapshots":
        items[0]["id"] = "doc-missing"
    elif mutation == "rendered_initial_current_not_marked_current":
        items[0]["is_current"] = False
    elif mutation == "multiple_current_items":
        project_documents["total_count"] = 2
        project_documents["rendered_count"] = 2
        project_documents["items"] = [
            items[0],
            {
                "id": "doc-2",
                "title": "Appendix.pdf",
                "status": "no_ocr_markdown",
                "is_current": True,
            },
        ]
        metadata["projectDocumentSnapshots"] = [
            _snapshot_metadata("doc-1", title="Paper.pdf"),
            _snapshot_metadata("doc-2", title="Appendix.pdf"),
        ]
    elif mutation == "current_item_mismatches_initial_current_id":
        metadata["initialCurrentPdfDocumentId"] = "doc-2"
        metadata["initialCurrentPdfPage"] = None
        project_documents["total_count"] = 2
        project_documents["truncated"] = True
        metadata["projectDocumentSnapshots"] = [
            _snapshot_metadata("doc-1", title="Paper.pdf"),
            _snapshot_metadata("doc-2", title="Appendix.pdf"),
        ]
    elif mutation == "initial_current_id_missing_from_snapshots":
        metadata["initialCurrentPdfDocumentId"] = "doc-missing"
        metadata["initialCurrentPdfPage"] = None
    elif mutation == "page_document_id_mismatch":
        metadata["initialCurrentPdfPage"]["document_id"] = "doc-2"
    elif mutation == "page_without_initial_current_id":
        metadata["initialCurrentPdfDocumentId"] = None
        items[0]["is_current"] = False
    elif mutation == "current_item_without_initial_current_id":
        metadata["initialCurrentPdfDocumentId"] = None
        metadata["initialCurrentPdfPage"] = None
    else:
        raise AssertionError(f"Unhandled mutation: {mutation}")

    return metadata


def _historical_context_baseline_metadata(
    mutation: str,
) -> dict[str, Any]:
    metadata = _copied_valid_context_baseline_metadata()
    items = metadata["projectDocuments"]["items"]

    if mutation == "title_mismatch":
        items[0]["title"] = "Different.pdf"
    elif mutation == "status_mismatch":
        metadata["projectDocumentSnapshots"][0]["ocr_markdown_sha256"] = "ocr-markdown"
    elif mutation == "truncated_manifest_omits_current_document":
        metadata = {
            "schemaVersion": 1,
            "projectDocuments": {
                "total_count": 2,
                "rendered_count": 1,
                "truncated": True,
                "items": [
                    {
                        "id": "doc-1",
                        "title": "Paper 1.pdf",
                        "status": "no_ocr_markdown",
                        "is_current": False,
                    }
                ],
            },
            "projectDocumentSnapshots": [
                _snapshot_metadata("doc-1", title="Paper 1.pdf"),
                _snapshot_metadata("doc-501", title="Paper 501.pdf"),
            ],
            "initialCurrentPdfName": "Paper 501.pdf",
            "initialCurrentPdfDocumentId": "doc-501",
            "initialCurrentPdfPage": None,
        }
    else:
        raise AssertionError(f"Unhandled mutation: {mutation}")

    return metadata


def _valid_context_baseline(metadata: object | None = None):
    baseline = pdf_chat_context_baseline_from_metadata(
        _valid_context_baseline_metadata() if metadata is None else metadata
    )
    assert baseline is not None
    return baseline


def test_project_document_baseline_snapshot_metadata_rejects_absent_digest_keys() -> (
    None
):
    snapshot = ProjectDocumentSnapshot.from_metadata(
        {
            "id": "doc-1",
            "title": "Old baseline.pdf",
            "status": "uploaded",
        }
    )

    assert snapshot is None


def test_selections_with_trusted_document_titles_ignores_unmatched_baseline_snapshot() -> (
    None
):
    selection = {
        "document_id": "other-doc",
        "text": "selected text",
        "pages": [],
    }
    baseline = _valid_context_baseline()

    enriched = selections_with_trusted_document_titles([selection], baseline)

    assert enriched == [selection]
    assert "document_title" not in enriched[0]


def test_selections_with_trusted_document_titles_uses_complete_baseline_snapshot() -> (
    None
):
    selection = {
        "document_id": "doc-1",
        "document_title": "Client title.pdf",
        "text": "selected text",
        "pages": [],
    }
    snapshot = _baseline_snapshot(title="  Complete\nsnapshot title.pdf  ")
    baseline = PdfChatContextBaseline(
        schema_version=1,
        project_documents={
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": snapshot.title,
                    "status": "no_ocr_markdown",
                    "is_current": False,
                }
            ],
        },
        project_document_snapshots=(snapshot,),
        initial_current_pdf_name=None,
        initial_current_pdf_document_id=None,
        initial_current_pdf_page=None,
    )

    enriched = selections_with_trusted_document_titles([selection], baseline)

    assert enriched == [
        {
            **selection,
            "document_title": "Complete snapshot title.pdf",
        }
    ]


def test_selections_with_trusted_titles_enriches_a_and_b_independently() -> None:
    snapshots = (
        _baseline_snapshot("doc-a", title="Trusted A.pdf"),
        _baseline_snapshot("doc-b", title="Trusted B.pdf"),
    )
    baseline = PdfChatContextBaseline(
        schema_version=1,
        project_documents={
            "total_count": 2,
            "rendered_count": 2,
            "truncated": False,
            "items": [
                {
                    "id": snapshot.id,
                    "title": snapshot.title,
                    "status": "no_ocr_markdown",
                    "is_current": False,
                }
                for snapshot in snapshots
            ],
        },
        project_document_snapshots=snapshots,
        initial_current_pdf_name=None,
        initial_current_pdf_document_id=None,
        initial_current_pdf_page=None,
    )
    selections = [
        {"document_id": "doc-a", "pages": [], "text": "A"},
        {"document_id": "doc-b", "pages": [], "text": "B"},
    ]

    enriched = selections_with_trusted_document_titles(selections, baseline)

    assert [item["document_id"] for item in enriched] == ["doc-a", "doc-b"]
    assert [item["document_title"] for item in enriched] == [
        "Trusted A.pdf",
        "Trusted B.pdf",
    ]


def test_current_pdf_state_from_thread_rejects_invalid_optional_page_fields() -> None:
    original_metadata = {
        "current_pdf_state": {
            "name": "paper.pdf",
            "document_id": "doc-1",
            "page": {
                "document_id": "doc-1",
                "page_index": 1,
                "page_number": 2,
                "markdown_start_line": False,
            },
        }
    }
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=original_metadata.copy(),
    )

    with pytest.raises(
        ChatCurrentPdfStateInvalidError,
        match="Persisted current PDF state metadata is invalid",
    ):
        current_pdf_state_from_thread(thread)

    assert thread.metadata_json == original_metadata


def test_pdf_chat_context_baseline_from_metadata_accepts_valid_full_baseline() -> None:
    baseline = pdf_chat_context_baseline_from_metadata(
        _valid_context_baseline_metadata()
    )

    assert baseline is not None
    assert baseline.to_metadata() == {
        "schemaVersion": 1,
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        "projectDocumentSnapshots": [_baseline_snapshot().to_metadata()],
        "initialCurrentPdfName": "Paper.pdf",
        "initialCurrentPdfDocumentId": "doc-1",
        "initialCurrentPdfPage": {
            "document_id": "doc-1",
            "page_index": 0,
            "page_number": 1,
            "markdown_start_line": None,
            "mapping_method": None,
        },
    }


def test_pdf_chat_context_baseline_from_metadata_accepts_valid_truncated_baseline() -> (
    None
):
    baseline = pdf_chat_context_baseline_from_metadata(
        _valid_truncated_context_baseline_metadata()
    )

    assert baseline is not None
    assert baseline.project_documents == {
        "total_count": 2,
        "rendered_count": 1,
        "truncated": True,
        "items": [
            {
                "id": "doc-1",
                "title": "Paper.pdf",
                "status": "no_ocr_markdown",
                "is_current": True,
            }
        ],
    }
    assert baseline.project_document_snapshots == (
        _baseline_snapshot("doc-1", title="Paper.pdf"),
        _baseline_snapshot("doc-2", title="Appendix.pdf"),
    )


def test_pdf_chat_context_baseline_from_metadata_accepts_historical_snapshot_count_mismatch() -> (
    None
):
    metadata = _copied_valid_context_baseline_metadata()
    project_documents = metadata["projectDocuments"]
    project_documents["total_count"] = 2
    project_documents["truncated"] = True

    baseline = pdf_chat_context_baseline_from_metadata(metadata)

    assert baseline is not None
    assert baseline.project_documents["total_count"] == 2
    assert baseline.project_documents["rendered_count"] == 1
    assert baseline.project_document_snapshots == (_baseline_snapshot(),)
    assert baseline.initial_current_pdf_document_id == "doc-1"
    assert baseline.initial_current_pdf_page == {
        "document_id": "doc-1",
        "page_index": 0,
        "page_number": 1,
        "markdown_start_line": None,
        "mapping_method": None,
    }


@pytest.mark.parametrize(
    "mutation",
    [
        "title_mismatch",
        "status_mismatch",
        "truncated_manifest_omits_current_document",
    ],
)
def test_pdf_chat_context_baseline_from_metadata_accepts_historical_rendered_values(
    mutation: str,
) -> None:
    baseline = pdf_chat_context_baseline_from_metadata(
        _historical_context_baseline_metadata(mutation)
    )

    assert baseline is not None


@pytest.mark.parametrize(
    "metadata",
    [
        {
            **_valid_context_baseline_metadata(),
            "projectDocumentIds": ["doc-1"],
            "debug": {"source": "legacy"},
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocumentSnapshots": [
                {**_baseline_snapshot().to_metadata(), "legacy_snapshot_key": "ignored"}
            ],
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocuments": {
                **cast(
                    dict[str, object],
                    _valid_context_baseline_metadata()["projectDocuments"],
                ),
                "extra": "legacy",
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocuments": {
                **cast(
                    dict[str, object],
                    _valid_context_baseline_metadata()["projectDocuments"],
                ),
                "items": [
                    {
                        "id": "doc-1",
                        "title": "Paper.pdf",
                        "status": "no_ocr_markdown",
                        "is_current": True,
                        "extra": "legacy",
                    }
                ],
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "initialCurrentPdfPage": {
                "document_id": "doc-1",
                "page_index": 0,
                "page_number": 1,
                "markdown_start_line": None,
                "mapping_method": None,
                "extra": "legacy",
            },
        },
    ],
)
def test_pdf_chat_context_baseline_from_metadata_normalizes_extra_keys(
    metadata: object,
) -> None:
    baseline = pdf_chat_context_baseline_from_metadata(metadata)
    expected = pdf_chat_context_baseline_from_metadata(
        _valid_context_baseline_metadata()
    )

    assert baseline == expected
    assert baseline is not None
    assert "projectDocumentIds" not in baseline.to_metadata()
    assert "debug" not in baseline.to_metadata()


@pytest.mark.parametrize(
    "metadata",
    [
        {
            key: value
            for key, value in _valid_context_baseline_metadata().items()
            if key != "schemaVersion"
        },
        {**_valid_context_baseline_metadata(), "schemaVersion": 2},
        {**_valid_context_baseline_metadata(), "schemaVersion": True},
    ],
)
def test_pdf_chat_context_baseline_from_metadata_rejects_unsupported_schema_version(
    metadata: object,
) -> None:
    assert pdf_chat_context_baseline_from_metadata(metadata) is None


@pytest.mark.parametrize(
    "metadata",
    [
        {
            **_valid_context_baseline_metadata(),
            "initialCurrentPdfPage": {
                "document_id": "doc-1",
                "page_index": False,
                "page_number": 1,
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "initialCurrentPdfName": 7,
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocuments": {
                "total_count": True,
                "rendered_count": 1,
                "truncated": False,
                "items": [],
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocumentSnapshots": [
                {
                    "id": "doc-1",
                    "title": "Partial legacy snapshot.pdf",
                    "status": "uploaded",
                }
            ],
        },
        {
            key: value
            for key, value in _valid_context_baseline_metadata().items()
            if key != "projectDocumentSnapshots"
        },
    ],
)
def test_pdf_chat_context_baseline_from_metadata_rejects_malformed_known_fields(
    metadata: object,
) -> None:
    assert pdf_chat_context_baseline_from_metadata(metadata) is None


@pytest.mark.parametrize(
    "mutation",
    [
        "rendered_count_mismatch",
        "rendered_count_exceeds_total",
        "negative_total_count",
        "negative_rendered_count",
        "untruncated_fewer_rendered_than_total",
        "truncated_all_documents_rendered",
        "duplicate_snapshot_ids",
        "duplicate_manifest_item_ids",
        "manifest_item_missing_from_snapshots",
        "rendered_initial_current_not_marked_current",
        "multiple_current_items",
        "current_item_mismatches_initial_current_id",
        "initial_current_id_missing_from_snapshots",
        "page_document_id_mismatch",
        "page_without_initial_current_id",
        "current_item_without_initial_current_id",
    ],
)
def test_pdf_chat_context_baseline_from_metadata_rejects_invalid_baselines(
    mutation: str,
) -> None:
    assert (
        pdf_chat_context_baseline_from_metadata(
            _invalid_context_baseline_metadata(mutation)
        )
        is None
    )


@pytest.mark.parametrize(
    "missing_key",
    [
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdfName",
        "initialCurrentPdfDocumentId",
        "initialCurrentPdfPage",
    ],
)
def test_pdf_chat_context_baseline_from_metadata_rejects_missing_required_fields(
    missing_key: str,
) -> None:
    metadata = _valid_context_baseline_metadata()
    metadata.pop(missing_key)

    assert pdf_chat_context_baseline_from_metadata(metadata) is None


async def test_missing_context_baseline_builds_and_persists() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "retained": "thread metadata",
        },
    )
    repository, thread = _thread_metadata(thread, loader)

    baseline = await ensure_context_baseline(
        repository=repository,
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page={
            "document_id": "doc-fresh",
            "page_index": 2,
            "page_number": 3,
        },
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 1
    assert loader.session.flush_calls == 1
    assert thread.metadata_json["retained"] == "thread metadata"
    assert thread.metadata_json["context_baseline"] == baseline.to_metadata()
    assert baseline.initial_current_pdf_name == "Fresh.pdf"
    assert baseline.initial_current_pdf_document_id == "doc-fresh"
    assert baseline.initial_current_pdf_page == {
        "document_id": "doc-fresh",
        "page_index": 2,
        "page_number": 3,
    }
    assert baseline.schema_version == 1
    assert baseline.project_document_snapshots == (document,)
    assert "projectDocumentIds" not in baseline.to_metadata()


async def test_missing_context_baseline_uses_explicit_thread_metadata_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    workspace_metadata = {
        "schema_version": 1,
        "open_document_ids": ["doc-fresh"],
        "active_document_id": "doc-fresh",
        "page_by_document_id": {},
    }
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "retained": "thread metadata",
            "thread_workspace_state": workspace_metadata,
        },
    )
    baseline_updates: list[PdfChatContextBaseline] = []
    original_set_baseline = ChatRepository.set_thread_context_baseline

    def track_set_baseline(
        self: ChatRepository,
        thread: ChatThread,
        *,
        baseline: PdfChatContextBaseline,
    ) -> None:
        baseline_updates.append(baseline)
        original_set_baseline(
            self,
            thread,
            baseline=baseline,
        )

    monkeypatch.setattr(
        ChatRepository,
        "set_thread_context_baseline",
        track_set_baseline,
    )
    repository, thread = _thread_metadata(thread, loader)

    baseline = await ensure_context_baseline(
        repository=repository,
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page=None,
        document_loader=cast(Any, loader),
    )

    assert baseline_updates == [baseline]
    assert thread.metadata_json["retained"] == "thread metadata"
    assert thread.metadata_json["thread_workspace_state"] == workspace_metadata
    assert thread.metadata_json["context_baseline"] == baseline.to_metadata()


async def test_malformed_existing_context_baseline_raises_without_rebuild() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    original_metadata = {
        "retained": "thread metadata",
        "context_baseline": {
            "initialCurrentPdfName": 7,
            "projectDocumentIds": ["legacy-doc"],
            "initialCurrentPdfPage": {
                "document_id": "legacy-doc",
                "page_index": False,
                "page_number": 1,
            },
        },
    }
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=original_metadata.copy(),
    )
    repository, thread = _thread_metadata(thread, loader)

    with pytest.raises(
        ChatContextBaselineInvalidError,
        match="Persisted chat context baseline metadata is invalid",
    ):
        await ensure_context_baseline(
            repository=repository,
            thread=thread,
            current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
            current_page={
                "document_id": "doc-fresh",
                "page_index": 2,
                "page_number": 3,
            },
            document_loader=cast(Any, loader),
        )

    assert loader.list_calls == 0
    assert loader.session.flush_calls == 0
    assert thread.metadata_json == original_metadata


async def test_invalid_existing_context_baseline_raises_without_rebuild() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    original_metadata = {
        "retained": "thread metadata",
        "context_baseline": _invalid_context_baseline_metadata(
            "duplicate_snapshot_ids"
        ),
    }
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=original_metadata.copy(),
    )
    repository, thread = _thread_metadata(thread, loader)

    with pytest.raises(
        ChatContextBaselineInvalidError,
        match="Persisted chat context baseline metadata is invalid",
    ):
        await ensure_context_baseline(
            repository=repository,
            thread=thread,
            current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
            current_page={
                "document_id": "doc-fresh",
                "page_index": 2,
                "page_number": 3,
            },
            document_loader=cast(Any, loader),
        )

    assert loader.list_calls == 0
    assert loader.session.flush_calls == 0
    assert thread.metadata_json == original_metadata


async def test_non_dict_thread_metadata_builds_and_persists_baseline() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=cast(Any, ["not", "metadata"]),
    )
    repository, thread = _thread_metadata(thread, loader)

    baseline = await ensure_context_baseline(
        repository=repository,
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page=None,
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 1
    assert loader.session.flush_calls == 1
    assert thread.metadata_json == {"context_baseline": baseline.to_metadata()}
    assert baseline.initial_current_pdf_name == "Fresh.pdf"
    assert baseline.initial_current_pdf_document_id == "doc-fresh"
    assert baseline.initial_current_pdf_page is None
    assert baseline.schema_version == 1
    assert baseline.project_document_snapshots == (document,)


async def test_valid_existing_context_baseline_reuses_without_rebuild() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    existing_baseline = _valid_context_baseline_metadata()
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "retained": "thread metadata",
            "context_baseline": existing_baseline,
        },
    )
    repository, thread = _thread_metadata(thread, loader)

    baseline = await ensure_context_baseline(
        repository=repository,
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page={
            "document_id": "doc-fresh",
            "page_index": 2,
            "page_number": 3,
        },
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 0
    assert loader.session.flush_calls == 0
    assert baseline == pdf_chat_context_baseline_from_metadata(existing_baseline)
    assert thread.metadata_json == {
        "retained": "thread metadata",
        "context_baseline": existing_baseline,
    }
