from __future__ import annotations

import hashlib
import subprocess
import sys
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select

from app.core.config import PipelineDiagnosticDetail, Settings, get_settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.alignment.service import (
    AlignmentBuildOrReplaceResult,
    AlignmentIndexService,
)
from app.documents.alignment.sources import AlignmentPageBuildSource
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.ocr_source import load_pdf_backed_ocr_layout_source
from app.documents.repositories.alignment import DocumentAlignmentRepository
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.ocr import DocumentOcrService, OcrSourcePdf
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProviderIdentity,
    OcrProviderMetadata,
)
from app.ingestion.ocr_providers.glm import GlmOcrProvider
from app.ingestion.ocr_providers.mineru import normalize_mineru_output
from app.ingestion.ocr_providers.mineru_runtime import MineruInvocationSettings
from app.observability.pipeline import PipelineTaskOutcome
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndex,
    build_pdf_line_index,
)
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from doc_processing.selection.source_hashes import build_artifact_source_digest_update
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.ingestion.document_ocr.scenarios import (
    _SOURCE_PDF_SELECT_RE,
    _assert_document_status,
    _events_for_document,
    _FakeGlmRuntimeManager,
    _FakeProvider,
    _SuccessfulAlignmentIndexService,
    _SuccessfulGlmParser,
)
from tests.ocr_fixtures import canonical_ocr_payload
from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


def test_ocr_parse_result_exposes_diagnostic_summary_fields() -> None:
    parse_result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="# Parsed OCR",
            blocks=canonical_ocr_payload("Parsed OCR", index=1),
        ),
        provider_metadata=OcrProviderMetadata(model="fake-model"),
    )

    assert parse_result.diagnostic_summary_fields() == {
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

from app.core.config import PipelineDiagnosticDetail, Settings
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProviderIdentity,
    OcrProviderMetadata,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent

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
            content=CanonicalOcrContent(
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

    def runtime_diagnostic_fields(self, *, verify_generation):
        return {"verify_generation": verify_generation}

class FakeRecorder:
    detail = PipelineDiagnosticDetail.VERBOSE

    def __init__(self):
        self.events = []

    def event_enabled(self, *, status):
        del status
        return True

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
    service = DocumentOcrService(
        session_factory,
        provider=provider,
        settings=get_settings(),
    )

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
        expected_digests = build_artifact_source_digest_update(
            markdown_text="# Parsed OCR",
            ocr_blocks=canonical_ocr_payload("Parsed OCR", index=1),
            source_pdf=None,
        )
        assert artifact.ocr_markdown_sha256 == expected_digests.ocr_markdown_sha256
        assert artifact.ocr_blocks_sha256 == expected_digests.ocr_blocks_sha256
        assert (
            artifact.source_pdf_sha256 == hashlib.sha256(b"%PDF-1.4 fake").hexdigest()
        )
        assert artifact.pdf_line_index_json == (
            _use_readable_pdf_line_index_for_fake_pdf_bytes.to_payload()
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
        session_factory,
        provider=_FakeProvider(),
        settings=get_settings(),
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
                content=CanonicalOcrContent(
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
        session_factory,
        provider=_FixtureProvider(),
        settings=get_settings(),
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
                "pipeline_generation_id": source.source.pipeline_generation_id,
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
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
            diagnostic_event_persistence_enabled=True,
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
        **runtime_payload,
    }
    assert runtime_events[
        "document_pipeline.ocr.runtime_ensure.ready"
    ].payload_json == {
        "stage": "runtime_ensure",
        **runtime_payload,
    }
    assert runtime_manager.calls == 1
    assert alignment_inputs == {
        "document_id": document_id,
        "markdown_text": expected_markdown,
        "ocr_blocks": expected_blocks,
        "source_pdf": b"%PDF-1.4 fake",
        "pipeline_generation_id": rebuild_source.source.pipeline_generation_id,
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

        async def scalar(self, statement: object) -> int:
            del statement
            return 1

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
        detail = PipelineDiagnosticDetail.VERBOSE

        def event_enabled(self, *, status: str) -> bool:
            del status
            return True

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
    expected_pipeline_generation_id = uuid4()
    service = DocumentOcrService(
        session_factory,
        settings=Settings(_env_file=None),
        provider=provider,
    )

    async def load_source_pdf(
        loaded_document_id: UUID,
        received_pipeline_generation_id: UUID,
    ) -> OcrSourcePdf:
        assert loaded_document_id == document_id
        assert received_pipeline_generation_id == expected_pipeline_generation_id
        return OcrSourcePdf(payload=source_pdf)

    def stage_recorder(recorded_document_id: UUID, correlation: object) -> _Recorder:
        assert recorded_document_id == document_id
        assert correlation is None
        return recorder

    monkeypatch.setattr(service, "_load_source_pdf", load_source_pdf)
    monkeypatch.setattr(service, "_stage_recorder", stage_recorder)

    outcome = await service.process_document(
        document_id,
        expected_pipeline_generation_id=expected_pipeline_generation_id,
    )

    expected_source = AlignmentSourceSnapshot(
        pipeline_generation_id=expected_pipeline_generation_id,
        content=CanonicalOcrContent(
            markdown=expected_markdown,
            blocks=expected_blocks,
        ),
        source_pdf=source_pdf,
    )
    assert outcome == PipelineTaskOutcome.COMPLETED
    assert provider.ready_calls == 1
    assert provider.parse_calls == 1
    assert stored_inputs == {
        "document_id": document_id,
        "source": expected_source,
        "pdf_line_index": _use_readable_pdf_line_index_for_fake_pdf_bytes,
        "expected_pipeline_generation_id": expected_pipeline_generation_id,
    }
    assert alignment_inputs == {
        "source": AlignmentPageBuildSource(
            document_id=document_id,
            ocr_revision=1,
            source=expected_source,
            pdf_line_index=_use_readable_pdf_line_index_for_fake_pdf_bytes,
        ),
        "commit_on_success": False,
    }
    assert stored_inputs["source"].content is normalized_result.content
    assert alignment_inputs["source"].source.content is normalized_result.content
    assert stored_inputs["source"].pipeline_generation_id == (
        expected_pipeline_generation_id
    )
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
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        source = AlignmentSourceSnapshot(
            pipeline_generation_id=document.pipeline_generation_id,
            content=result.content,
            source_pdf=source_pdf,
        )
        stored = await DocumentArtifactRepository(
            session
        ).store_ocr_success_artifact_if_generation_current(
            document_id=document_id,
            expected_pipeline_generation_id=document.pipeline_generation_id,
            source=source,
            pdf_line_index=_use_readable_pdf_line_index_for_fake_pdf_bytes,
        )
        assert stored is True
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
        expected_digests = build_artifact_source_digest_update(
            markdown_text=result.content.markdown,
            ocr_blocks=result.content.borrow_blocks(),
            source_pdf=None,
        )
        assert {
            "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
            "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
        } == {
            "ocr_markdown_sha256": expected_digests.ocr_markdown_sha256,
            "ocr_blocks_sha256": expected_digests.ocr_blocks_sha256,
        }
        assert "\x00" not in artifact.ocr_markdown
        assert "images/temporary.png" not in artifact.ocr_markdown
        assert rebuild_source.source.content.markdown == result.content.markdown
        assert (
            rebuild_source.source.content.copy_blocks() == result.content.copy_blocks()
        )
        assert rebuild_source.source.pipeline_generation_id == (
            source.pipeline_generation_id
        )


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
    content = CanonicalOcrContent(
        markdown="Stable persisted OCR",
        blocks=original_blocks,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
    source = AlignmentSourceSnapshot(
        pipeline_generation_id=generation_id,
        content=content,
        source_pdf=source_pdf,
    )
    expected_blocks = content.copy_blocks()
    expected_digests = build_artifact_source_digest_update(
        markdown_text=content.markdown,
        ocr_blocks=content.borrow_blocks(),
        source_pdf=None,
    )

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
            document = await session.get(Document, document_id)
            assert document is not None
            await DocumentPipelineStateService(session).store_ocr_success(
                document_id=document_id,
                source=source,
                pdf_line_index=_use_readable_pdf_line_index_for_fake_pdf_bytes,
                expected_pipeline_generation_id=document.pipeline_generation_id,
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
    } == {
        "ocr_markdown_sha256": expected_digests.ocr_markdown_sha256,
        "ocr_blocks_sha256": expected_digests.ocr_blocks_sha256,
        "source_pdf_sha256": artifact.source_pdf_sha256,
    }
    assert rebuild_source.source.content.markdown == "Stable persisted OCR"
    assert rebuild_source.source.content.copy_blocks() == expected_blocks
    assert rebuild_source.source.content.page_count == 2
    assert rebuild_source.source.content.block_count == 1
    assert rebuild_source.source.pipeline_generation_id == generation_id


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
            settings=get_settings(),
        )
        await service.process_document(document_id)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert len(source_pdf_selects) == 1, "\n\n".join(source_pdf_selects)
