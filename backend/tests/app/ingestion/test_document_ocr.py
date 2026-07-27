from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import logging
import re
from pathlib import Path
import subprocess
import sys
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select

from app.core.config import Settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.enums import DocumentStatus
from app.documents.alignment.service import (
    AlignmentBuildOrReplaceResult,
    AlignmentIndexService,
    AlignmentInvariantError,
)
from app.documents.alignment.sources import (
    AlignmentPageBuildSource,
    AlignmentSourceOcrNotReadyError,
)
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.repositories.alignment import DocumentAlignmentRepository
from app.documents.repositories.documents import DocumentsRepository
from app.documents.ocr_source import load_pdf_backed_ocr_layout_source
from app.ingestion.ocr import (
    DocumentOcrService,
    OcrSourcePdf,
    OcrSourcePdfMissingError,
)
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProviderIdentity,
    OcrProviderMetadata,
)
from app.ingestion.ocr_providers.glm import GlmOcrProvider
from app.ingestion.ocr_providers.mineru import normalize_mineru_output
from app.ingestion.ocr_providers.mineru_runtime import (
    MineruInvocationSettings,
)
from app.observability.models import ObservabilityEvent
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.layout.ocr_content import CanonicalOcrContent
from doc_processing.layout.pdf_line_index import PdfLineIndex, build_pdf_line_index
from doc_processing.selection.alignment import AlignmentSourceUnsupportedError
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot
from tests.ocr_fixtures import canonical_ocr_payload
from tests.app.factories import default_ocr_source_pdf
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.observability.logging_helpers import capture_app_logger
from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


_SOURCE_PDF_SELECT_RE = re.compile(r"\bdocument_artifacts(?:_\d+)?\.source_pdf\b")


@pytest.fixture(autouse=True)
def _use_readable_pdf_line_index_for_fake_pdf_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> PdfLineIndex:
    """Keep orchestration tests focused while their providers use marker bytes."""

    line_index = build_pdf_line_index(default_ocr_source_pdf())
    monkeypatch.setattr(
        "app.ingestion.ocr.build_pdf_line_index",
        lambda _source_pdf: line_index,
    )
    return line_index


class _FakeGlmParseResponse:
    def __init__(self, markdown_result: str, json_result: object) -> None:
        self.markdown_result = markdown_result
        self.json_result = json_result


class _SuccessfulGlmParser:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def parse(self, path: str, save_layout_visualization: bool = False):
        assert Path(path).exists()
        assert Path(path).read_bytes() == b"%PDF-1.4 fake"
        assert save_layout_visualization is False
        return _FakeGlmParseResponse(
            markdown_result="# Parsed OCR",
            json_result=canonical_ocr_payload("Parsed OCR", index=1),
        )


class _FailingGlmParser(_SuccessfulGlmParser):
    def parse(self, path: str, save_layout_visualization: bool = False):
        raise RuntimeError("ocr failed")


class _SuccessfulAlignmentIndexService:
    async def build_or_replace_all_alignment_pages_from_source(
        self, **kwargs
    ) -> AlignmentBuildOrReplaceResult:
        source = kwargs["source"]
        assert source.source.content.markdown == "# Parsed OCR"
        assert source.source.content.copy_blocks() == canonical_ocr_payload(
            "Parsed OCR", index=1
        )
        assert source.source.source_pdf == b"%PDF-1.4 fake"
        assert kwargs["commit_on_success"] is False
        return AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=1)


class _SourceContractFailingAlignmentIndexService:
    async def build_or_replace_all_alignment_pages_from_source(
        self, **kwargs
    ) -> AlignmentBuildOrReplaceResult:
        del kwargs
        raise AlignmentSourceOcrNotReadyError("OCR source is not ready")


def _parser_returning_json_result(json_result: object) -> type[_SuccessfulGlmParser]:
    class _Parser(_SuccessfulGlmParser):
        def parse(self, path: str, save_layout_visualization: bool = False):
            assert Path(path).exists()
            assert Path(path).read_bytes() == b"%PDF-1.4 fake"
            assert save_layout_visualization is False
            return _FakeGlmParseResponse(
                markdown_result="# Parsed OCR",
                json_result=json_result,
            )

    return _Parser


class _FakeProvider:
    identity = OcrProviderIdentity(name="fake-ocr", version="1.0")

    def __init__(self) -> None:
        self.ready_calls = 0
        self.parse_calls = 0

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        assert verify_generation is False
        self.ready_calls += 1

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        assert source_pdf == b"%PDF-1.4 fake"
        self.parse_calls += 1
        return OcrParseResult(
            content=CanonicalOcrContent.from_admitted(
                markdown="# Parsed OCR",
                blocks=canonical_ocr_payload("Parsed OCR", index=1),
            ),
            provider_metadata=OcrProviderMetadata(model="fake-model"),
        )

    def runtime_observability_payload(
        self,
        *,
        verify_generation: bool,
    ) -> dict[str, object]:
        return {
            "ocr_api_host": "127.0.0.1",
            "ocr_api_port": 8080,
            "ocr_manage_container": True,
            "verify_generation": verify_generation,
        }


class _PausedParseProvider(_FakeProvider):
    def __init__(self) -> None:
        super().__init__()
        self.parse_started = asyncio.Event()
        self.resume_parse = asyncio.Event()

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        self.parse_started.set()
        await self.resume_parse.wait()
        return await super().parse_pdf(source_pdf)


class _FailingReadyProvider(_FakeProvider):
    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        del verify_generation
        raise RuntimeError("runtime failed")


class _FailingParseProvider(_FakeProvider):
    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        del source_pdf
        raise RuntimeError("ocr failed")


class _BlocklessProvider(_FakeProvider):
    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        assert source_pdf == b"%PDF-1.4 fake"
        self.parse_calls += 1
        return OcrParseResult(
            content=CanonicalOcrContent.from_admitted(
                markdown="Caption remains in Markdown",
                blocks=[[]],
            ),
        )


class _FakeGlmRuntimeManager:
    def __init__(self) -> None:
        self.calls = 0

    async def ensure_runtime_async(self, *, verify_generation: bool = True) -> None:
        assert verify_generation is False
        self.calls += 1


def test_ocr_parse_result_exposes_summary_payload() -> None:
    parse_result = OcrParseResult(
        content=CanonicalOcrContent.from_admitted(
            markdown="# Parsed OCR",
            blocks=canonical_ocr_payload("Parsed OCR", index=1),
        ),
        provider_metadata=OcrProviderMetadata(model="fake-model"),
    )

    assert parse_result.summary_payload() == {
        "markdown_char_count": len("# Parsed OCR"),
        "page_count": 1,
        "block_count": 1,
        "ocr_model": "fake-model",
    }


@pytest.mark.toolchain
def test_document_ocr_service_import_and_injected_provider_avoid_glm_imports() -> None:
    script = """
import asyncio
import importlib.abc
import sys

BLOCKED_IMPORTS = {
    "glmocr",
    "app.ingestion.ocr_providers.glm",
    "app.ingestion.ocr_providers.glm_runtime",
}

class BlockGlmImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        del path, target
        if any(
            fullname == blocked or fullname.startswith(f"{blocked}.")
            for blocked in BLOCKED_IMPORTS
        ):
            raise ImportError(f"blocked GLM import: {fullname}")
        return None

sys.meta_path.insert(0, BlockGlmImports())

from app.core.config import Settings
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProviderIdentity,
    OcrProviderMetadata,
)
from doc_processing.layout.ocr_content import CanonicalOcrContent

assert BLOCKED_IMPORTS.isdisjoint(sys.modules)

class FakeProvider:
    identity = OcrProviderIdentity(name="fake-ocr", version="1.0")

    def __init__(self):
        self.ready_calls = 0
        self.parse_calls = 0

    async def ensure_ready(self, *, verify_generation=True):
        assert verify_generation is False
        self.ready_calls += 1

    async def parse_pdf(self, source_pdf):
        assert source_pdf == b"%PDF-1.4 isolated"
        self.parse_calls += 1
        return OcrParseResult(
            content=CanonicalOcrContent.from_admitted(
                markdown="# Isolated OCR",
                blocks=[
                    [
                        {
                            "index": 4,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [1, 2, 3, 4],
                            "polygon": [[1, 2], [3, 2], [3, 4], [1, 4]],
                            "content": "Isolated OCR",
                        }
                    ]
                ],
            ),
            provider_metadata=OcrProviderMetadata(model="fake-model"),
        )

    def runtime_observability_payload(self, *, verify_generation):
        return {"verify_generation": verify_generation}

class FakeRecorder:
    def __init__(self):
        self.events = []

    async def record(self, **kwargs):
        self.events.append((kwargs["stage"], kwargs["status"]))

provider = FakeProvider()
service = DocumentOcrService(
    object(),
    settings=Settings(_env_file=None),
    provider=provider,
)
assert service.provider is provider

async def exercise_service_paths():
    recorder = FakeRecorder()
    await service._ensure_runtime_observed(recorder)
    result = await service._parse_document_observed(
        b"%PDF-1.4 isolated",
        recorder,
    )
    assert result.content.markdown == "# Isolated OCR"
    assert result.content.copy_blocks()[0][0]["content"] == "Isolated OCR"
    assert recorder.events == [
        ("runtime_ensure", "started"),
        ("runtime_ensure", "ready"),
        ("parse", "started"),
        ("parse", "succeeded"),
    ]

asyncio.run(exercise_service_paths())
assert provider.ready_calls == 1
assert provider.parse_calls == 1
assert BLOCKED_IMPORTS.isdisjoint(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )

    assert result.returncode == 0, result.stderr


async def _events_for_document(session_factory, document_id: UUID):
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id
                )
            )
        ).all()


async def _event_by_type(session_factory, document_id: UUID, event_type: str):
    events = await _events_for_document(session_factory, document_id)
    return next(event for event in events if event.event_type == event_type)


async def _assert_document_status(
    session_factory,
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == status


def _ocr_service_with(
    monkeypatch,
    session_factory,
    *,
    alignment_build_or_replace=None,
    provider=None,
) -> DocumentOcrService:
    if alignment_build_or_replace is not None:
        monkeypatch.setattr(
            AlignmentIndexService,
            "build_or_replace_all_alignment_pages_from_source",
            alignment_build_or_replace,
        )
    return DocumentOcrService(
        session_factory,
        provider=provider or _FakeProvider(),
    )


def _payload_subset(
    payload_json: dict[str, Any],
    expected_payload: dict[str, Any],
) -> bool:
    return {key: payload_json[key] for key in expected_payload} == expected_payload


async def test_document_ocr_service_persists_results(
    session_factory,
    app_factory,
    monkeypatch,
    _use_readable_pdf_line_index_for_fake_pdf_bytes: PdfLineIndex,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    provider = _FakeProvider()
    service = DocumentOcrService(session_factory, provider=provider)

    from doc_processing.selection import source_hashes

    original_sha256_hex = source_hashes.sha256_hex

    def reject_source_pdf_rehash(data: bytes | str) -> str:
        if isinstance(data, bytes):
            raise AssertionError("OCR must reuse the canonical document digest")
        return original_sha256_hex(data)

    monkeypatch.setattr(source_hashes, "sha256_hex", reject_source_pdf_rehash)

    await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "# Parsed OCR"
        assert artifact.ocr_blocks_json == canonical_ocr_payload("Parsed OCR", index=1)
        expected_source = AlignmentSourceSnapshot(
            content=CanonicalOcrContent.from_admitted(
                markdown="# Parsed OCR",
                blocks=canonical_ocr_payload("Parsed OCR", index=1),
            ),
            source_pdf=b"%PDF-1.4 fake",
            source_pdf_sha256=hashlib.sha256(b"%PDF-1.4 fake").hexdigest(),
        )
        assert (
            artifact.ocr_markdown_sha256
            == expected_source.source_hashes.ocr_markdown_sha256
        )
        assert (
            artifact.ocr_blocks_sha256
            == expected_source.source_hashes.ocr_blocks_sha256
        )
        assert (
            artifact.source_pdf_sha256
            == expected_source.source_hashes.source_pdf_sha256
        )
        assert artifact.pdf_line_index_json == (
            _use_readable_pdf_line_index_for_fake_pdf_bytes.to_payload()
        )
        assert artifact.pdf_line_index_source_pdf_sha256 == (
            expected_source.source_hashes.source_pdf_sha256
        )
        assert "ocr_provider" not in DocumentArtifact.__table__.columns
        assert "ocr_provider_version" not in DocumentArtifact.__table__.columns

    assert provider.ready_calls == 1
    assert provider.parse_calls == 1


async def test_ocr_builds_pdf_line_index_once_and_downstream_layout_reuses_it(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
    _use_readable_pdf_line_index_for_fake_pdf_bytes: PdfLineIndex,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    build_inputs: list[bytes] = []

    def build_once(source_pdf: bytes) -> PdfLineIndex:
        build_inputs.append(source_pdf)
        return _use_readable_pdf_line_index_for_fake_pdf_bytes

    monkeypatch.setattr("app.ingestion.ocr.build_pdf_line_index", build_once)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )

    await DocumentOcrService(
        session_factory, provider=_FakeProvider()
    ).process_document(document_id)
    first = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    second = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert build_inputs == [b"%PDF-1.4 fake"]
    assert first.ocr_source.pdf_line_index == second.ocr_source.pdf_line_index


async def test_successful_ocr_alignment_replaces_pages_once(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Mapped OCR text.")
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=source_fixture.source_pdf
    )

    class _FixtureProvider(_FakeProvider):
        async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
            assert source_pdf == source_fixture.source_pdf
            return OcrParseResult(
                content=CanonicalOcrContent.from_admitted(
                    markdown=source_fixture.markdown_text,
                    blocks=source_fixture.ocr_blocks,
                )
            )

    delete_calls: list[UUID] = []
    original_delete = DocumentAlignmentRepository.delete_alignment_pages

    async def count_delete(self, *, document_id: UUID) -> None:
        delete_calls.append(document_id)
        await original_delete(self, document_id=document_id)

    monkeypatch.setattr("app.ingestion.ocr.build_pdf_line_index", build_pdf_line_index)
    monkeypatch.setattr(
        DocumentAlignmentRepository,
        "delete_alignment_pages",
        count_delete,
    )

    await DocumentOcrService(
        session_factory, provider=_FixtureProvider()
    ).process_document(document_id)

    assert delete_calls == [document_id]
    await _assert_document_status(
        session_factory, document_id, DocumentStatus.ocr_ready
    )


async def test_glm_provider_service_preserves_artifact_hash_and_alignment_fixture(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    expected_markdown = "# Parsed OCR"
    expected_blocks = canonical_ocr_payload("Parsed OCR", index=1)
    expected_hashes = {
        "ocr_markdown_sha256": (
            "b375889e6866fadc5c8304906138bf1772960a03dc60a9d0f83766aabe41b2ea"
        ),
        "ocr_blocks_sha256": (
            "ec8201c445f7730a3d629a411de986aae15930d2cf66da86961fc3cb99c5d574"
        ),
        "source_pdf_sha256": (
            "932d2676c1e461ba50d559bba416fbc6af8da1f74309ae81370c615223d0e349"
        ),
    }
    alignment_inputs: dict[str, object] = {}

    async def capture_alignment_inputs(self, **kwargs):
        del self
        source = kwargs["source"]
        alignment_inputs.update(
            {
                "document_id": source.document_id,
                "markdown_text": source.source.content.markdown,
                "ocr_blocks": source.source.content.copy_blocks(),
                "source_pdf": source.source.source_pdf,
                "source_hashes": source.source.source_hashes.as_alignment_json(),
                "commit_on_success": kwargs["commit_on_success"],
            }
        )
        return AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=1)

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm._build_glm_ocr_parser",
        _SuccessfulGlmParser,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        capture_alignment_inputs,
    )
    runtime_manager = _FakeGlmRuntimeManager()
    service = DocumentOcrService(
        session_factory,
        provider=GlmOcrProvider(
            Settings(_env_file=None),
            runtime_manager=runtime_manager,
        ),
    )

    await service.process_document(document_id)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        rebuild_source = await DocumentsRepository(
            session
        ).get_alignment_page_build_source(document_id)
        assert artifact is not None
        assert rebuild_source is not None
        assert {
            "source_pdf": artifact.source_pdf,
            "ocr_markdown": artifact.ocr_markdown,
            "ocr_blocks_json": artifact.ocr_blocks_json,
            "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
            "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
            "source_pdf_sha256": artifact.source_pdf_sha256,
            "rag_manifest_json": artifact.rag_manifest_json,
        } == {
            "source_pdf": b"%PDF-1.4 fake",
            "ocr_markdown": expected_markdown,
            "ocr_blocks_json": expected_blocks,
            **expected_hashes,
            "rag_manifest_json": None,
        }

    runtime_events = {
        event.event_type: event
        for event in await _events_for_document(session_factory, document_id)
    }
    runtime_payload = {
        "ocr_provider": "glmocr",
        "ocr_provider_version": "0.1.5",
        "ocr_api_host": "127.0.0.1",
        "ocr_api_port": 8080,
        "ocr_manage_container": True,
        "verify_generation": False,
    }
    assert runtime_events[
        "document_pipeline.ocr.runtime_ensure.started"
    ].payload_json == {
        "stage": "runtime_ensure",
        "status": "started",
        **runtime_payload,
    }
    assert runtime_events[
        "document_pipeline.ocr.runtime_ensure.ready"
    ].payload_json == {
        "stage": "runtime_ensure",
        "status": "ready",
        **runtime_payload,
    }
    assert runtime_manager.calls == 1
    assert alignment_inputs == {
        "document_id": document_id,
        "markdown_text": expected_markdown,
        "ocr_blocks": expected_blocks,
        "source_pdf": b"%PDF-1.4 fake",
        "source_hashes": expected_hashes,
        "commit_on_success": False,
    }


async def test_mineru_provider_service_preserves_canonical_persistence_and_hashes(
    monkeypatch,
    _use_readable_pdf_line_index_for_fake_pdf_bytes: PdfLineIndex,
) -> None:
    document_id = uuid4()
    source_pdf = b"%PDF-1.4 fake"
    raw_markdown = (
        "# MinerU OCR\n\nTable caption\n\n"
        "<table><tr><td>A</td></tr></table>\n\n"
        "![](images/chart.png)\n"
    )
    expected_markdown = (
        "# MinerU OCR\n\nTable caption\n\n<table><tr><td>A</td></tr></table>\n\n\n"
    )
    expected_blocks = [
        [
            {
                "index": 0,
                "label": "text",
                "native_label": "paragraph",
                "bbox_2d": [10, 20, 300, 60],
                "polygon": [[10, 20], [300, 20], [300, 60], [10, 60]],
                "content": "MinerU OCR",
            },
            {
                "index": 1,
                "label": "table",
                "native_label": "table",
                "bbox_2d": [20, 80, 200, 300],
                "polygon": [[20, 80], [200, 80], [200, 300], [20, 300]],
                "content": "<table><tr><td>A</td></tr></table>",
            },
        ]
    ]
    normalized_result = normalize_mineru_output(
        markdown=raw_markdown,
        content_list=[
            [
                {
                    "type": "paragraph",
                    "content": {
                        "paragraph_content": [{"type": "text", "content": "MinerU OCR"}]
                    },
                    "bbox": [10, 20, 300, 60],
                },
                {
                    "type": "table",
                    "content": {
                        "table_caption": [{"type": "text", "content": "Table caption"}],
                        "html": "<table><tr><td>A</td></tr></table>",
                    },
                    "bbox": [20, 80, 200, 300],
                },
                {
                    "type": "image",
                    "content": {},
                },
            ]
        ],
        invocation=MineruInvocationSettings(),
    )

    class _MineruFixtureProvider(_FakeProvider):
        identity = OcrProviderIdentity(name="mineru", version="3.4.0")

        async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
            assert source_pdf == b"%PDF-1.4 fake"
            self.parse_calls += 1
            return normalized_result

    class _Session:
        commit_calls = 0

        async def commit(self) -> None:
            self.commit_calls += 1

    session = _Session()

    @asynccontextmanager
    async def session_factory():
        yield session

    stored_inputs: dict[str, Any] = {}

    class _StateService:
        def __init__(self, received_session: object) -> None:
            assert received_session is session

        async def store_ocr_success(self, **kwargs) -> None:
            stored_inputs.update(kwargs)

    class _Recorder:
        async def record(self, **kwargs) -> None:
            del kwargs

    recorder = _Recorder()
    alignment_inputs: dict[str, object] = {}

    async def stub_alignment_build(self, **kwargs):
        del self
        alignment_inputs.update(
            {
                "source": kwargs["source"],
                "commit_on_success": kwargs["commit_on_success"],
            }
        )
        return AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=1)

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        stub_alignment_build,
    )
    monkeypatch.setattr(
        "app.ingestion.ocr.DocumentPipelineStateService",
        _StateService,
    )
    provider = _MineruFixtureProvider()
    service = DocumentOcrService(
        session_factory,
        settings=Settings(_env_file=None),
        provider=provider,
    )

    async def load_source_pdf(loaded_document_id: UUID) -> OcrSourcePdf:
        assert loaded_document_id == document_id
        return OcrSourcePdf(
            payload=source_pdf,
            sha256=hashlib.sha256(source_pdf).hexdigest(),
        )

    def stage_recorder(recorded_document_id: UUID, correlation: object) -> _Recorder:
        assert recorded_document_id == document_id
        assert correlation is None
        return recorder

    monkeypatch.setattr(service, "_load_source_pdf", load_source_pdf)
    monkeypatch.setattr(service, "_stage_recorder", stage_recorder)

    outcome = await service.process_document(document_id)

    expected_source = AlignmentSourceSnapshot(
        content=CanonicalOcrContent.from_admitted(
            markdown=expected_markdown,
            blocks=expected_blocks,
        ),
        source_pdf=source_pdf,
        source_pdf_sha256=hashlib.sha256(source_pdf).hexdigest(),
    )
    expected_hashes = expected_source.source_hashes.as_alignment_json()
    assert outcome == PipelineTaskOutcome.COMPLETED
    assert provider.ready_calls == 1
    assert provider.parse_calls == 1
    assert stored_inputs == {
        "document_id": document_id,
        "source": expected_source,
        "pdf_line_index": _use_readable_pdf_line_index_for_fake_pdf_bytes,
    }
    assert alignment_inputs == {
        "source": AlignmentPageBuildSource(
            document_id=document_id,
            source=expected_source,
            pdf_line_index=_use_readable_pdf_line_index_for_fake_pdf_bytes,
        ),
        "commit_on_success": False,
    }
    assert stored_inputs["source"].content is normalized_result.content
    assert alignment_inputs["source"].source.content is normalized_result.content
    assert stored_inputs["source"].source_hashes.as_artifact_update() == expected_hashes
    assert session.commit_calls == 1


async def test_mineru_admitted_values_and_hashes_survive_exact_sql_round_trip(
    session_factory,
    app_factory,
    _use_readable_pdf_line_index_for_fake_pdf_bytes: PdfLineIndex,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    source_pdf = b"%PDF exact MinerU source"
    result = normalize_mineru_output(
        markdown=(
            "Miner\x00U OCR\n\n![](images/temporary.png)\nCaption\x00 retained\n"
        ),
        content_list=[
            [
                {
                    "type": "paragraph",
                    "content": {
                        "paragraph_content": [
                            {"type": "text", "content": "Miner\x00U OCR"}
                        ]
                    },
                    "bbox": [10, 20, 300, 60],
                },
                {
                    "type": "image",
                    "content": {
                        "image_source": {"path": "images/temporary.png"},
                        "image_caption": [
                            {"type": "text", "content": "Caption\x00 retained"}
                        ],
                    },
                    "bbox": [20, 80, 200, 300],
                },
            ]
        ],
        invocation=MineruInvocationSettings(),
    )
    source = AlignmentSourceSnapshot(
        content=result.content,
        source_pdf=source_pdf,
    )

    async with session_factory() as session:
        await DocumentArtifactRepository(session).store_ocr_success_artifact(
            document_id=document_id,
            source=source,
            pdf_line_index=_use_readable_pdf_line_index_for_fake_pdf_bytes,
        )
        await session.commit()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        rebuild_source = await DocumentsRepository(
            session
        ).get_alignment_page_build_source(document_id)
        assert artifact is not None
        assert rebuild_source is not None
        assert artifact.ocr_markdown == result.content.markdown
        assert artifact.ocr_blocks_json == result.content.copy_blocks()
        assert {
            "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
            "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
            "source_pdf_sha256": artifact.source_pdf_sha256,
        } == source.source_hashes.as_artifact_update()
        assert "\x00" not in artifact.ocr_markdown
        assert "images/temporary.png" not in artifact.ocr_markdown
        assert rebuild_source.source.content.markdown == result.content.markdown
        assert (
            rebuild_source.source.content.copy_blocks() == result.content.copy_blocks()
        )
        assert rebuild_source.source.source_hashes == source.source_hashes


async def test_canonical_content_mutation_isolation_survives_ocr_persistence(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
    _use_readable_pdf_line_index_for_fake_pdf_bytes: PdfLineIndex,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    source_pdf = b"%PDF mutation-isolated source"
    original_blocks: OcrBlocksPayload = [
        canonical_ocr_payload("Stable persisted OCR", index=4)[0],
        [],
    ]
    content = CanonicalOcrContent.from_admitted(
        markdown="Stable persisted OCR",
        blocks=original_blocks,
    )
    source = AlignmentSourceSnapshot(content=content, source_pdf=source_pdf)
    expected_blocks = content.copy_blocks()
    expected_hashes = source.source_hashes

    original_blocks[0][0]["content"] = "mutated constructor input"
    original_blocks.append(canonical_ocr_payload("injected page")[0])
    caller_blocks = content.copy_blocks()
    caller_blocks[0][0]["content"] = "mutated caller copy"
    caller_blocks.clear()

    real_copy_blocks = CanonicalOcrContent.copy_blocks

    def unexpected_persistence_copy(
        _canonical_content: CanonicalOcrContent,
    ) -> OcrBlocksPayload:
        raise AssertionError("OCR persistence copied the canonical block graph")

    with monkeypatch.context() as context:
        context.setattr(CanonicalOcrContent, "copy_blocks", unexpected_persistence_copy)
        async with session_factory() as session:
            await DocumentPipelineStateService(session).store_ocr_success(
                document_id=document_id,
                source=source,
                pdf_line_index=_use_readable_pdf_line_index_for_fake_pdf_bytes,
            )
            await session.commit()

    assert real_copy_blocks(content) == expected_blocks

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        rebuild_source = await DocumentsRepository(
            session
        ).get_alignment_page_build_source(document_id)

    assert artifact is not None
    assert rebuild_source is not None
    assert artifact.ocr_markdown == "Stable persisted OCR"
    assert artifact.ocr_blocks_json == expected_blocks
    assert {
        "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
        "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
        "source_pdf_sha256": artifact.source_pdf_sha256,
    } == expected_hashes.as_artifact_update()
    assert rebuild_source.source.content.markdown == "Stable persisted OCR"
    assert rebuild_source.source.content.copy_blocks() == expected_blocks
    assert rebuild_source.source.content.page_count == 2
    assert rebuild_source.source.content.block_count == 1
    assert rebuild_source.source.source_hashes == expected_hashes


async def test_document_ocr_service_does_not_reselect_source_pdf_during_storage(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    source_pdf_selects: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        normalized = " ".join(statement.lower().split())
        if normalized.startswith("select") and _SOURCE_PDF_SELECT_RE.search(normalized):
            source_pdf_selects.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        service = DocumentOcrService(
            session_factory,
            provider=_FakeProvider(),
        )
        await service.process_document(document_id)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert len(source_pdf_selects) == 1, "\n\n".join(source_pdf_selects)


async def test_document_ocr_service_records_success_stage_events(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
    )

    with capture_app_logger(caplog, logging.INFO, "app.ingestion.ocr"):
        await service.process_document(document_id)

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    expected_types = {
        "document_pipeline.ocr.runtime_ensure.started",
        "document_pipeline.ocr.runtime_ensure.ready",
        "document_pipeline.ocr.parse.started",
        "document_pipeline.ocr.parse.succeeded",
        "document_pipeline.ocr.storage.started",
        "document_pipeline.ocr.storage.completed",
        "document_pipeline.ocr.alignment_build_or_replace.started",
        "document_pipeline.ocr.alignment_build_or_replace.completed",
    }
    assert expected_types <= set(by_type)

    runtime_ready = by_type["document_pipeline.ocr.runtime_ensure.ready"]
    assert runtime_ready.duration_ms is not None
    assert runtime_ready.pipeline_phase == "ocr"
    assert runtime_ready.payload_json["ocr_api_host"] == "127.0.0.1"
    assert runtime_ready.payload_json["ocr_api_port"] == 8080
    assert runtime_ready.payload_json["ocr_manage_container"] is True
    assert runtime_ready.payload_json["verify_generation"] is False

    expected_summary_payload = {
        "markdown_char_count": len("# Parsed OCR"),
        "page_count": 1,
        "block_count": 1,
        "ocr_model": "fake-model",
    }
    parse_succeeded = by_type["document_pipeline.ocr.parse.succeeded"]
    assert parse_succeeded.duration_ms is not None
    assert _payload_subset(parse_succeeded.payload_json, expected_summary_payload)

    storage_started = by_type["document_pipeline.ocr.storage.started"]
    assert _payload_subset(storage_started.payload_json, expected_summary_payload)

    storage_completed = by_type["document_pipeline.ocr.storage.completed"]
    assert storage_completed.duration_ms is not None
    assert _payload_subset(storage_completed.payload_json, expected_summary_payload)
    assert storage_completed.payload_json["alignment_pages_built_or_replaced"] is True

    alignment_completed = by_type[
        "document_pipeline.ocr.alignment_build_or_replace.completed"
    ]
    assert alignment_completed.duration_ms is not None
    assert alignment_completed.payload_json["alignment_pages_built_or_replaced"] is True
    for logged_event in events:
        assert logged_event.document_id == document_id
        assert logged_event.celery_task_id is None
        assert logged_event.parent_request_id is None
        assert logged_event.pipeline_phase == "ocr"
        assert logged_event.payload_json["ocr_provider"] == "fake-ocr"
        assert logged_event.payload_json["ocr_provider_version"] == "1.0"

    stage_logs = [
        record for record in caplog.records if record.name == "app.ingestion.ocr"
    ]
    assert stage_logs
    assert all(record.ocr_provider == "fake-ocr" for record in stage_logs)
    assert all(record.ocr_provider_version == "1.0" for record in stage_logs)


async def test_document_ocr_service_clears_stale_statement_index(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    async with session_factory() as session:
        payload = {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Stale statement.",
                }
            ]
        }
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1}
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                payload
            ),
            ocr_markdown=artifact.ocr_markdown or "",
        )
        await session.commit()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
    )

    await service.process_document(document_id)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.rag_manifest_json is None
        statement = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert statement is None
        assert chunk is None


async def test_document_ocr_service_suppresses_stale_source_publication(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=b"%PDF-1.4 fake",
        annotated_pdf=None,
    )
    provider = _PausedParseProvider()
    processing = asyncio.create_task(
        DocumentOcrService(session_factory, provider=provider).process_document(
            document_id
        )
    )
    await provider.parse_started.wait()

    replacement_pdf = default_ocr_source_pdf()
    replacement_blocks = canonical_ocr_payload("Newer OCR", index=9)
    await app_factory.add_artifact(
        document_id,
        source_pdf=replacement_pdf,
        ocr_markdown="# Newer OCR",
        ocr_blocks_json=replacement_blocks,
        rag_manifest_json={"revision": "newer"},
    )
    provider.resume_parse.set()

    assert await processing is PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.ocr_pending
    assert artifact.source_pdf == replacement_pdf
    assert artifact.ocr_markdown == "# Newer OCR"
    assert artifact.ocr_blocks_json == replacement_blocks
    assert artifact.rag_manifest_json == {"revision": "newer"}
    storage_event = await _event_by_type(
        session_factory,
        document_id,
        "document_pipeline.ocr.storage.skipped",
    )
    assert storage_event.payload_json["stale_source"] is True


async def test_document_ocr_service_marks_document_failed_on_exception(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    service = DocumentOcrService(session_factory, provider=_FailingParseProvider())

    with capture_app_logger(caplog, logging.INFO, "app.ingestion.ocr"):
        with pytest.raises(RuntimeError, match="ocr failed"):
            await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    failure = next(
        event
        for event in events
        if event.event_type == "document_pipeline.ocr.parse.failed"
    )
    assert failure.level == "error"
    assert failure.error_type == "RuntimeError"
    assert failure.error_message == "ocr failed"
    assert failure.duration_ms is not None
    assert failure.payload_json["stage"] == "parse"
    assert failure.payload_json["ocr_provider"] == "fake-ocr"
    assert failure.payload_json["ocr_provider_version"] == "1.0"
    parse_failure_log = next(
        record for record in caplog.records if record.message == "OCR parse failed."
    )
    assert parse_failure_log.ocr_provider == "fake-ocr"
    assert parse_failure_log.ocr_provider_version == "1.0"


async def test_blockless_provider_result_fails_before_storage_and_marks_document_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    provider = _BlocklessProvider()
    service = DocumentOcrService(session_factory, provider=provider)

    with pytest.raises(ValueError, match="at least one retained text block"):
        await service.process_document(document_id)

    assert provider.ready_calls == 1
    assert provider.parse_calls == 1
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.failed
        assert artifact.ocr_markdown is None
        assert artifact.ocr_blocks_json is None

    events = await _events_for_document(session_factory, document_id)
    event_types = {event.event_type for event in events}
    assert "document_pipeline.ocr.parse.failed" in event_types
    assert "document_pipeline.ocr.storage.started" not in event_types


async def test_document_ocr_service_fails_before_runtime_for_missing_source_pdf(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=None)

    provider = _FakeProvider()
    service = DocumentOcrService(session_factory, provider=provider)

    with pytest.raises(
        OcrSourcePdfMissingError, match="does not have source PDF bytes"
    ):
        await service.process_document(document_id)

    assert provider.ready_calls == 0
    assert provider.parse_calls == 0
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.load_source_pdf.failed" not in by_type
    assert "document_pipeline.ocr.precondition.failed" in by_type
    assert "document_pipeline.ocr.runtime_ensure.started" not in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.precondition.failed"]
    assert failure.level == "error"
    assert failure.error_type == "OcrSourcePdfMissingError"
    assert failure.error_message is not None
    assert "does not have source PDF bytes" in failure.error_message
    assert failure.payload_json["reason"] == "missing_source_pdf"
    assert failure.payload_json["stage"] == "precondition"
    assert failure.payload_json["status"] == "failed"


async def test_document_ocr_service_records_load_failure_for_unexpected_source_pdf_error(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    provider = _FakeProvider()

    async def fail_load_source_pdf(self, loaded_document_id: UUID) -> bytes:
        assert loaded_document_id == document_id
        raise RuntimeError("load failed")

    monkeypatch.setattr(
        DocumentOcrService,
        "_load_source_pdf",
        fail_load_source_pdf,
    )
    service = DocumentOcrService(session_factory, provider=provider)

    with pytest.raises(RuntimeError, match="load failed"):
        await service.process_document(document_id)

    assert provider.ready_calls == 0
    assert provider.parse_calls == 0
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.precondition.failed" not in by_type
    assert "document_pipeline.ocr.load_source_pdf.failed" in by_type
    assert "document_pipeline.ocr.runtime_ensure.started" not in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.load_source_pdf.failed"]
    assert failure.level == "error"
    assert failure.error_type == "RuntimeError"
    assert failure.error_message == "load failed"
    assert failure.payload_json["stage"] == "load_source_pdf"
    assert failure.payload_json["status"] == "failed"


async def test_document_ocr_service_skips_missing_document_without_events(
    session_factory,
) -> None:
    document_id = uuid4()

    outcome = await DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
    ).process_document(document_id)

    assert outcome == PipelineTaskOutcome.SKIPPED
    assert await _events_for_document(session_factory, document_id) == []


async def test_document_ocr_service_records_runtime_ensure_failure(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    service = DocumentOcrService(
        session_factory,
        provider=_FailingReadyProvider(),
    )

    with capture_app_logger(caplog, logging.INFO, "app.ingestion.ocr"):
        with pytest.raises(RuntimeError, match="runtime failed"):
            await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.runtime_ensure.started" in by_type
    assert "document_pipeline.ocr.runtime_ensure.failed" in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.runtime_ensure.failed"]
    assert failure.error_type == "RuntimeError"
    assert failure.error_message == "runtime failed"
    assert failure.payload_json["stage"] == "runtime_ensure"
    assert failure.payload_json["ocr_provider"] == "fake-ocr"
    assert failure.payload_json["ocr_provider_version"] == "1.0"
    readiness_failure_log = next(
        record
        for record in caplog.records
        if record.message == "OCR runtime_ensure failed."
    )
    assert readiness_failure_log.ocr_provider == "fake-ocr"
    assert readiness_failure_log.ocr_provider_version == "1.0"


async def test_document_ocr_service_records_storage_failure(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_store_ocr_success_and_build_or_replace_alignment_pages(
        self, *args, **kwargs
    ):
        raise RuntimeError("storage failed")

    monkeypatch.setattr(
        DocumentOcrService,
        "_store_ocr_success_and_build_or_replace_alignment_pages",
        fail_store_ocr_success_and_build_or_replace_alignment_pages,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
    )

    with pytest.raises(RuntimeError, match="storage failed"):
        await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.storage.started" in by_type
    assert "document_pipeline.ocr.storage.failed" in by_type
    failure = by_type["document_pipeline.ocr.storage.failed"]
    assert failure.error_type == "RuntimeError"
    assert failure.error_message == "storage failed"
    assert failure.payload_json["stage"] == "storage"


async def test_document_ocr_service_skips_when_document_disappears_during_storage(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def missing_store_ocr_success_and_build_or_replace_alignment_pages(
        self, *args, **kwargs
    ):
        raise DocumentPipelineDocumentMissing(f"Document {document_id} was not found.")

    monkeypatch.setattr(
        DocumentOcrService,
        "_store_ocr_success_and_build_or_replace_alignment_pages",
        missing_store_ocr_success_and_build_or_replace_alignment_pages,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
    )

    outcome = await service.process_document(document_id)

    assert outcome == PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.ocr_pending

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.storage.started" in by_type
    assert "document_pipeline.ocr.storage.skipped" in by_type
    assert "document_pipeline.ocr.storage.failed" not in by_type
    skipped = by_type["document_pipeline.ocr.storage.skipped"]
    assert skipped.level == "info"
    assert skipped.error_type is None
    assert skipped.payload_json["missing_document"] is True
    assert skipped.payload_json["stage"] == "storage"
    assert skipped.payload_json["status"] == "skipped"


@pytest.mark.parametrize(
    ("failure", "expected_exception"),
    [
        pytest.param("runtime", RuntimeError, id="runtime alignment failure"),
        pytest.param("invariant", AlignmentInvariantError, id="alignment invariant"),
    ],
)
async def test_document_ocr_service_fails_on_unexpected_alignment_error(
    session_factory,
    app_factory,
    monkeypatch,
    failure: str,
    expected_exception: type[Exception],
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_build_or_replace_alignment_pages_from_source(self, **kwargs):
        del self, kwargs
        if failure == "runtime":
            raise RuntimeError("alignment failed")
        raise AlignmentInvariantError(
            f"Alignment build for document {document_id} produced no page shards."
        )

    service = _ocr_service_with(
        monkeypatch,
        session_factory,
        alignment_build_or_replace=fail_build_or_replace_alignment_pages_from_source,
    )

    with pytest.raises(expected_exception):
        await service.process_document(document_id)

    await _assert_document_status(
        session_factory,
        document_id,
        DocumentStatus.failed,
    )


async def test_document_ocr_service_records_expected_unsupported_alignment_warning(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def reject_unsupported_source(self, **kwargs):
        del self, kwargs
        raise AlignmentSourceUnsupportedError("source geometry is unsupported")

    service = _ocr_service_with(
        monkeypatch,
        session_factory,
        alignment_build_or_replace=reject_unsupported_source,
    )

    with capture_app_logger(caplog, logging.WARNING, "app.ingestion.ocr"):
        await service.process_document(document_id)

    await _assert_document_status(
        session_factory, document_id, DocumentStatus.ocr_ready
    )
    warning = await _event_by_type(
        session_factory,
        document_id,
        "document_pipeline.ocr.alignment_build_or_replace.warning",
    )
    assert warning.level == "warning"
    assert warning.error_type == "AlignmentSourceUnsupportedError"
    assert warning.error_message == "source geometry is unsupported"
    assert warning.duration_ms is not None
    assert warning.payload_json["alignment_pages_built_or_replaced"] is False
    warning_logs = [
        record for record in caplog.records if record.name == "app.ingestion.ocr"
    ]
    assert warning_logs
    assert all(record.ocr_provider == "fake-ocr" for record in warning_logs)


async def test_document_ocr_service_fails_on_alignment_source_contract_error(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SourceContractFailingAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
    )

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.alignment_build_or_replace.warning" not in by_type
    failure = by_type["document_pipeline.ocr.storage.failed"]
    assert failure.error_type == "AlignmentSourceOcrNotReadyError"
    assert failure.payload_json["stage"] == "storage"


async def test_document_ocr_service_db_logging_failure_does_not_break_ocr(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_record_event(self, **kwargs):
        raise RuntimeError("db logging failed")

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    monkeypatch.setattr(
        "app.observability.repository.ObservabilityRepository.record_event",
        fail_record_event,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
    )

    await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "# Parsed OCR"


@pytest.mark.parametrize(
    ("json_result", "message"),
    [
        ({"pages": []}, "OCR payload must be a list of pages"),
        (
            [[{"content": "missing required OCR block fields"}]],
            "missing keys",
        ),
    ],
)
async def test_document_ocr_service_marks_document_failed_on_invalid_ocr_payload(
    session_factory,
    app_factory,
    monkeypatch,
    json_result: object,
    message: str,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm._build_glm_ocr_parser",
        _parser_returning_json_result(json_result),
    )
    runtime_manager = _FakeGlmRuntimeManager()
    service = DocumentOcrService(
        session_factory,
        provider=GlmOcrProvider(runtime_manager=runtime_manager),
    )

    with pytest.raises(ValueError, match=message):
        await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.failed
        assert artifact.ocr_markdown is None
        assert artifact.ocr_blocks_json is None

    assert runtime_manager.calls == 1
