from __future__ import annotations

from copy import deepcopy
from typing import Any, cast
from uuid import uuid4

import pytest

from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
)
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.context.types import (
    ChatContextBaselineInvalidError,
    PdfChatContextBaseline,
)
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.baseline import (
    ensure_context_baseline,
    selections_with_trusted_document_titles,
)
from app.chat.schemas import ActiveSelectionRequest
from app.projects.snapshots import ProjectDocumentSnapshot


def _document(
    document_id: str = "doc-1",
    title: str = "Paper.pdf",
    *,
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


def _baseline() -> PdfChatContextBaseline:
    document = _document()
    return PdfChatContextBaseline(
        schema_version=2,
        project_documents={
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": document.id,
                    "title": document.title,
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        project_document_snapshots=(document,),
        initial_current_pdf=CurrentPdfContext(
            name=document.title,
            document_id=document.id,
            page=CurrentPdfPage(
                page_index=2,
                markdown_window=CurrentPdfMarkdownLineWindow(
                    start_line=11,
                    end_line=18,
                    confidence="high",
                ),
            ),
        ),
    )


def _valid_context_baseline_metadata() -> dict[str, Any]:
    return cast(dict[str, Any], _baseline().to_metadata())


def _copied_valid_context_baseline_metadata() -> dict[str, Any]:
    return deepcopy(_valid_context_baseline_metadata())


def _valid_truncated_context_baseline_metadata() -> dict[str, Any]:
    return {
        "schemaVersion": 2,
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
        "initialCurrentPdf": {
            "name": "Paper.pdf",
            "document_id": "doc-1",
            "page": None,
        },
    }


def _historical_context_baseline_metadata(mutation: str) -> dict[str, Any]:
    metadata = _copied_valid_context_baseline_metadata()
    items = metadata["projectDocuments"]["items"]

    if mutation == "title_mismatch":
        items[0]["title"] = "Different.pdf"
    elif mutation == "status_mismatch":
        metadata["projectDocumentSnapshots"][0]["ocr_markdown_sha256"] = "ocr-markdown"
    elif mutation == "truncated_manifest_omits_current_document":
        metadata = {
            "schemaVersion": 2,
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
            "initialCurrentPdf": {
                "name": "Paper 501.pdf",
                "document_id": "doc-501",
                "page": None,
            },
        }
    else:
        raise AssertionError(f"Unhandled mutation: {mutation}")

    return metadata


def _selection_snapshot(
    document_id: str,
    *,
    document_title: str | None = None,
    text: str = "selected text",
) -> ChatSelectionSnapshot:
    return ActiveSelectionRequest.model_validate(
        {
            "document_id": document_id,
            "document_title": document_title,
            "text": text,
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
        }
    ).to_chat_selection_snapshot()


class _Session:
    def __init__(self) -> None:
        self.flush_calls = 0

    async def flush(self) -> None:
        self.flush_calls += 1


class _Loader:
    def __init__(self, documents: list[ProjectDocumentSnapshot]) -> None:
        self.session = _Session()
        self.documents = documents
        self.list_calls = 0

    async def list(self) -> list[ProjectDocumentSnapshot]:
        self.list_calls += 1
        return list(self.documents)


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


def test_selections_with_trusted_document_titles_ignores_unmatched_snapshot() -> None:
    selection = _selection_snapshot(str(uuid4()))

    enriched = selections_with_trusted_document_titles([selection], _baseline())

    assert enriched == [selection]
    assert enriched[0].document_title is None


def test_selections_with_trusted_document_titles_uses_complete_snapshot() -> None:
    document_id = str(uuid4())
    selection = _selection_snapshot(document_id, document_title="Client title.pdf")
    snapshot = _document(document_id, "  Complete\nsnapshot title.pdf  ")
    baseline = PdfChatContextBaseline(
        schema_version=2,
        project_documents={
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": document_id,
                    "title": snapshot.title,
                    "status": "no_ocr_markdown",
                    "is_current": False,
                }
            ],
        },
        project_document_snapshots=(snapshot,),
        initial_current_pdf=CurrentPdfContext(),
    )

    enriched = selections_with_trusted_document_titles([selection], baseline)

    assert enriched == [selection.with_document_title("Complete snapshot title.pdf")]


def test_selections_with_trusted_titles_enriches_each_snapshot_independently() -> None:
    document_a_id = str(uuid4())
    document_b_id = str(uuid4())
    snapshots = (
        _document(document_a_id, "Trusted A.pdf"),
        _document(document_b_id, "Trusted B.pdf"),
    )
    baseline = PdfChatContextBaseline(
        schema_version=2,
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
        initial_current_pdf=CurrentPdfContext(),
    )
    selections = [
        _selection_snapshot(document_a_id, text="A"),
        _selection_snapshot(document_b_id, text="B"),
    ]

    enriched = selections_with_trusted_document_titles(selections, baseline)

    assert [str(item.document_id) for item in enriched] == [
        document_a_id,
        document_b_id,
    ]
    assert [item.document_title for item in enriched] == [
        "Trusted A.pdf",
        "Trusted B.pdf",
    ]


def test_pdf_chat_context_baseline_round_trips_one_current_pdf_value() -> None:
    baseline = _baseline()
    metadata = baseline.to_metadata()

    assert metadata["schemaVersion"] == 2
    assert set(metadata) == {
        "schemaVersion",
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdf",
    }
    assert PdfChatContextBaseline.from_metadata(metadata) == baseline


@pytest.mark.parametrize(
    "status",
    ["no_ocr_markdown", "ocr_markdown_no_rag_chunks", "fully_indexed"],
)
def test_pdf_chat_context_baseline_round_trips_model_document_status(
    status: str,
) -> None:
    metadata = _copied_valid_context_baseline_metadata()
    metadata["projectDocuments"]["items"][0]["status"] = status

    baseline = PdfChatContextBaseline.from_metadata(metadata)

    assert baseline.project_documents["items"][0]["status"] == status
    assert baseline.to_metadata() == metadata


def test_pdf_chat_context_baseline_rejects_unknown_model_document_status() -> None:
    metadata = _copied_valid_context_baseline_metadata()
    metadata["projectDocuments"]["items"][0]["status"] = "uploaded"

    with pytest.raises(
        ChatContextBaselineInvalidError,
        match="version 2 is mechanically undecodable",
    ):
        PdfChatContextBaseline.from_metadata(metadata)


def test_pdf_chat_context_baseline_hydrates_nested_runtime_values() -> None:
    metadata = _valid_truncated_context_baseline_metadata()

    baseline = PdfChatContextBaseline.from_metadata(metadata)

    assert baseline.project_documents == metadata["projectDocuments"]
    assert baseline.project_document_snapshots == (
        _document("doc-1", "Paper.pdf"),
        _document("doc-2", "Appendix.pdf"),
    )
    assert baseline.initial_current_pdf == CurrentPdfContext(
        name="Paper.pdf",
        document_id="doc-1",
    )
    assert baseline.to_metadata() == metadata


def test_pdf_chat_context_baseline_preserves_historical_snapshot_count_mismatch() -> (
    None
):
    metadata = _copied_valid_context_baseline_metadata()
    metadata["projectDocuments"]["total_count"] = 2
    metadata["projectDocuments"]["truncated"] = True

    baseline = PdfChatContextBaseline.from_metadata(metadata)

    assert baseline.to_metadata() == metadata


@pytest.mark.parametrize(
    "historical_variant",
    [
        "title_mismatch",
        "status_mismatch",
        "truncated_manifest_omits_current_document",
    ],
)
def test_pdf_chat_context_baseline_preserves_supported_historical_v2_values(
    historical_variant: str,
) -> None:
    metadata = _historical_context_baseline_metadata(historical_variant)

    baseline = PdfChatContextBaseline.from_metadata(metadata)

    assert baseline.to_metadata() == metadata


@pytest.mark.parametrize("schema_version", [None, 1, True, "2"])
def test_pdf_chat_context_baseline_rejects_unsupported_schema_version(
    schema_version: object,
) -> None:
    metadata = _copied_valid_context_baseline_metadata()
    if schema_version is None:
        metadata.pop("schemaVersion")
    else:
        metadata["schemaVersion"] = schema_version

    with pytest.raises(
        ChatContextBaselineInvalidError,
        match=f"unsupported schema version {schema_version!r}",
    ):
        PdfChatContextBaseline.from_metadata(metadata)


@pytest.mark.parametrize("metadata", [None, [], "not a baseline"])
def test_pdf_chat_context_baseline_rejects_present_non_object(metadata: object) -> None:
    with pytest.raises(
        ChatContextBaselineInvalidError,
        match="present value must be an object",
    ):
        PdfChatContextBaseline.from_metadata(metadata)


@pytest.mark.parametrize(
    "metadata, reason",
    [
        (
            {
                key: value
                for key, value in _valid_context_baseline_metadata().items()
                if key != "projectDocumentSnapshots"
            },
            "missing keys",
        ),
        (
            {**_valid_context_baseline_metadata(), "debug": "unexpected"},
            "unexpected keys",
        ),
        (
            {
                **_valid_context_baseline_metadata(),
                "projectDocumentSnapshots": [
                    {
                        "id": "doc-1",
                        "title": "Partial snapshot.pdf",
                        "status": "uploaded",
                    }
                ],
            },
            r"projectDocumentSnapshots\[0\] has missing keys",
        ),
    ],
)
def test_pdf_chat_context_baseline_rejects_mechanically_undecodable_v2(
    metadata: object,
    reason: str,
) -> None:
    with pytest.raises(ChatContextBaselineInvalidError, match=reason):
        PdfChatContextBaseline.from_metadata(metadata)


@pytest.mark.parametrize(
    "field_path, invalid_value",
    [
        (("projectDocuments", "total_count"), True),
        (("projectDocuments", "rendered_count"), False),
        (("projectDocuments", "truncated"), 0),
        (("projectDocuments", "items", 0, "id"), 7),
        (("projectDocuments", "items", 0, "title"), False),
        (("projectDocuments", "items", 0, "status"), None),
        (("projectDocuments", "items", 0, "is_current"), 1),
        (("projectDocumentSnapshots", 0, "id"), 7),
        (("projectDocumentSnapshots", 0, "title"), False),
        (("projectDocumentSnapshots", 0, "status"), None),
        (("projectDocumentSnapshots", 0, "checksum_sha256"), True),
        (("initialCurrentPdf", "name"), 7),
        (("initialCurrentPdf", "document_id"), False),
        (("initialCurrentPdf", "page", "page_index"), False),
        (
            (
                "initialCurrentPdf",
                "page",
                "markdown_window",
                "start_line",
            ),
            False,
        ),
        (
            ("initialCurrentPdf", "page", "markdown_window", "end_line"),
            "18",
        ),
        (
            ("initialCurrentPdf", "page", "markdown_window", "confidence"),
            "unavailable",
        ),
    ],
)
def test_pdf_chat_context_baseline_rejects_invalid_scalar_shapes(
    field_path: tuple[str | int, ...],
    invalid_value: object,
) -> None:
    metadata = _copied_valid_context_baseline_metadata()
    target: Any = metadata
    for key in field_path[:-1]:
        target = target[key]
    target[field_path[-1]] = invalid_value

    with pytest.raises(
        ChatContextBaselineInvalidError,
        match="version 2 is mechanically undecodable",
    ):
        PdfChatContextBaseline.from_metadata(metadata)


def test_pdf_chat_context_baseline_rejects_partial_current_pdf_metadata() -> None:
    metadata = _copied_valid_context_baseline_metadata()
    metadata["initialCurrentPdf"]["page"]["markdown_window"] = {
        "start_line": 1,
        "end_line": 2,
    }

    with pytest.raises(
        ChatContextBaselineInvalidError,
        match="version 2 is mechanically undecodable",
    ):
        PdfChatContextBaseline.from_metadata(metadata)


async def test_missing_context_baseline_builds_and_persists_new_shape() -> None:
    document = _document("doc-fresh", "Fresh.pdf")
    loader = _Loader([document])
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={"retained": "value"},
    )
    repository = ChatRepository(cast(Any, loader.session))
    current_pdf = CurrentPdfContext(
        name=document.title,
        document_id=document.id,
        page=CurrentPdfPage(page_index=4, markdown_window=None),
    )

    baseline = await ensure_context_baseline(
        repository=repository,
        thread=thread,
        current_pdf=current_pdf,
        document_loader=cast(Any, loader),
    )

    assert baseline.initial_current_pdf is current_pdf
    assert baseline.schema_version == 2
    assert baseline.project_document_snapshots == (document,)
    assert baseline.project_documents == {
        "total_count": 1,
        "rendered_count": 1,
        "truncated": False,
        "items": [
            {
                "id": "doc-fresh",
                "title": "Fresh.pdf",
                "status": "no_ocr_markdown",
                "is_current": True,
            }
        ],
    }
    assert loader.list_calls == 1
    assert loader.session.flush_calls == 1
    assert thread.metadata_json == {
        "retained": "value",
        "context_baseline": baseline.to_metadata(),
    }


async def test_missing_context_baseline_uses_explicit_thread_metadata_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _document("doc-fresh", "Fresh.pdf")
    loader = _Loader([document])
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
        original_set_baseline(self, thread, baseline=baseline)

    monkeypatch.setattr(
        ChatRepository,
        "set_thread_context_baseline",
        track_set_baseline,
    )

    baseline = await ensure_context_baseline(
        repository=ChatRepository(cast(Any, loader.session)),
        thread=thread,
        current_pdf=CurrentPdfContext(
            name="Fresh.pdf",
            document_id="doc-fresh",
        ),
        document_loader=cast(Any, loader),
    )

    assert baseline_updates == [baseline]
    assert thread.metadata_json == {
        "retained": "thread metadata",
        "thread_workspace_state": workspace_metadata,
        "context_baseline": baseline.to_metadata(),
    }


@pytest.mark.parametrize(
    "invalid_baseline, error_match",
    [
        (None, "present value must be an object"),
        ([], "present value must be an object"),
        (
            {**_valid_context_baseline_metadata(), "schemaVersion": 1},
            "unsupported schema version 1",
        ),
    ],
)
async def test_present_invalid_context_baseline_raises_without_rebuild(
    invalid_baseline: object,
    error_match: str,
) -> None:
    loader = _Loader([_document("doc-fresh", "Fresh.pdf")])
    original_metadata = {
        "retained": "thread metadata",
        "context_baseline": invalid_baseline,
    }
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=deepcopy(original_metadata),
    )

    with pytest.raises(ChatContextBaselineInvalidError, match=error_match):
        await ensure_context_baseline(
            repository=ChatRepository(cast(Any, loader.session)),
            thread=thread,
            current_pdf=CurrentPdfContext(
                name="Fresh.pdf",
                document_id="doc-fresh",
            ),
            document_loader=cast(Any, loader),
        )

    assert loader.list_calls == 0
    assert loader.session.flush_calls == 0
    assert thread.metadata_json == original_metadata


async def test_non_dict_thread_metadata_builds_and_persists_baseline() -> None:
    document = _document("doc-fresh", "Fresh.pdf")
    loader = _Loader([document])
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=cast(Any, ["not", "metadata"]),
    )

    baseline = await ensure_context_baseline(
        repository=ChatRepository(cast(Any, loader.session)),
        thread=thread,
        current_pdf=CurrentPdfContext(
            name="Fresh.pdf",
            document_id="doc-fresh",
        ),
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 1
    assert loader.session.flush_calls == 1
    assert thread.metadata_json == {"context_baseline": baseline.to_metadata()}
    assert baseline.initial_current_pdf == CurrentPdfContext(
        name="Fresh.pdf",
        document_id="doc-fresh",
    )


async def test_valid_existing_context_baseline_reuses_without_rebuild() -> None:
    loader = _Loader([_document("doc-fresh", "Fresh.pdf")])
    existing_baseline = _valid_context_baseline_metadata()
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "retained": "thread metadata",
            "context_baseline": existing_baseline,
        },
    )

    baseline = await ensure_context_baseline(
        repository=ChatRepository(cast(Any, loader.session)),
        thread=thread,
        current_pdf=CurrentPdfContext(
            name="Later.pdf",
            document_id="doc-later",
        ),
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 0
    assert loader.session.flush_calls == 0
    assert baseline == PdfChatContextBaseline.from_metadata(existing_baseline)
    assert thread.metadata_json == {
        "retained": "thread metadata",
        "context_baseline": existing_baseline,
    }
