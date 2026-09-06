from __future__ import annotations

from dataclasses import replace

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

import app.external_sources.indexing as indexing_module
from app.core.config import Settings
from app.external_sources.background_sync import ExternalSourceSyncStateService
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import ExternalSourceChunkingConfig
from app.external_sources.indexing import (
    ExternalSourceDocumentPreparation,
    ExternalSourcePreparationGroupBounds,
    PreparedExternalSourceDocument,
    ExternalSourcePipelineRevisions,
    ExternalSourcePublicationExpectation,
    ExternalSourceStoredInput,
    external_source_index_fingerprint,
    external_source_pipeline_migration,
    external_source_pipeline_revisions,
    external_source_preparation_group_admission,
    external_source_preparation_group_resources,
    external_source_publication_expectation,
    prepare_external_source_document,
    prepare_external_source_documents,
    publish_prepared_external_source_document,
    publish_external_source_projection_metadata,
)
from app.external_sources.models import ExternalSourceDocument, ExternalSourceSetting
from app.external_sources.parsing import parse_nlab_document
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.stored_projection import reusable_chunk_embeddings
from app.settings.external_sources import ExternalSourceSettingsService


class _EmbeddingRuntime:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.calls: list[tuple[list[str], int]] = []

    def embed_texts(self, texts: list[str], *, batch_size: int) -> list[list[float]]:
        self.calls.append((texts, batch_size))
        return [
            [float(index + 10)] * self.dimensions for index, _text in enumerate(texts)
        ]


def test_reusable_vectors_reference_the_publication_expectation_snapshot() -> None:
    settings = Settings(_env_file=None, pgvector_dimensions=3)
    revisions = external_source_pipeline_revisions(settings)
    document = parse_nlab_document("pages/reuse/content.md", "Reusable.\n")
    [chunk] = build_external_source_chunks(document)
    vector = (1.0, 2.0, 3.0)
    expectation = ExternalSourcePublicationExpectation(
        document_id=None,
        index_fingerprint=revisions.serialize(),
        stored_inputs=(
            ExternalSourceStoredInput(
                chunk_key=chunk.chunk_key,
                model_text=chunk.model_text,
                embedding=vector,
            ),
        ),
    )

    reusable = reusable_chunk_embeddings(
        expectation,
        (chunk,),
        revisions,
        expected_dimensions=3,
    )

    assert reusable is not None
    assert reusable[0] is vector


def test_default_external_limits_match_pdf_and_rebuild_previous_projections() -> None:
    settings = Settings(_env_file=None)
    config = ExternalSourceChunkingConfig()
    assert (
        (
            settings.external_source_chunk_soft_min_chars,
            settings.external_source_chunk_soft_max_chars,
        )
        == (config.soft_min_chars, config.soft_max_chars)
        == (
            settings.app_rag_min_chunk_chars,
            settings.app_rag_chunk_max_chars,
        )
        == (1_000, 4_000)
    )
    previous = Settings(
        _env_file=None,
        external_source_chunk_soft_min_chars=600,
        external_source_chunk_soft_max_chars=10_000,
    )
    migration = external_source_pipeline_migration(
        external_source_index_fingerprint(previous), settings
    )
    assert migration.model_projection
    assert not migration.requires_source_enumeration
    current = external_source_pipeline_migration(
        external_source_index_fingerprint(settings), settings
    )
    assert not current.model_projection


def test_pipeline_fingerprint_serializes_only_canonical_v1() -> None:
    revisions = external_source_pipeline_revisions(Settings(_env_file=None))

    serialized = revisions.serialize()

    assert serialized.startswith("external-source-pipeline-v1;")
    assert ";model_projection=" in serialized
    assert ";display=" in serialized
    assert ExternalSourcePipelineRevisions.parse(serialized) == revisions
    assert revisions.rendering == (revisions.model_projection, revisions.display)


@pytest.mark.parametrize(
    "fingerprint",
    [
        "",
        "external-source-pipeline-v0;parser=a",
        "external-source-pipeline-v1;parser=a;resolution=b;"
        "model_projection=c;embeddings=e",
        "external-source-pipeline-v1;parser=a;resolution=b;"
        "display=d;model_projection=c;embeddings=e",
        "external-source-pipeline-v1;parser=a;resolution=b;"
        "model_projection=c;display=;embeddings=e",
    ],
)
def test_pipeline_migration_fails_closed_for_unknown_or_malformed_fingerprint(
    fingerprint: str,
) -> None:
    with pytest.raises(ValueError, match="pipeline fingerprint"):
        external_source_pipeline_migration(fingerprint, Settings(_env_file=None))


@pytest.mark.parametrize(
    "model_version_name",
    ["EXTERNAL_SOURCE_MODEL_RENDERER_VERSION", "EXTERNAL_SOURCE_CHUNKER_VERSION"],
)
def test_pipeline_migration_classifies_split_projection_dimensions(
    monkeypatch: pytest.MonkeyPatch,
    model_version_name: str,
) -> None:
    settings = Settings(_env_file=None)
    completed = external_source_index_fingerprint(settings)

    monkeypatch.setattr(
        indexing_module,
        "EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION",
        "external-source-display-markdown-test",
    )
    display = external_source_pipeline_migration(completed, settings)

    assert display.display_only
    assert display.rendering
    assert not display.requires_source_enumeration
    assert (
        display.parser,
        display.resolution,
        display.model_projection,
        display.display,
        display.embeddings,
    ) == (False, False, False, True, False)

    monkeypatch.setattr(
        indexing_module,
        model_version_name,
        "external-source-model-projection-test",
    )
    model_projection = external_source_pipeline_migration(completed, settings)
    assert model_projection.model_projection
    assert not model_projection.requires_source_enumeration


async def test_prepare_document_reuses_vectors_per_chunk_and_embeds_only_missing() -> (
    None
):
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=3,
        embedding_batch_size=2,
    )
    document = parse_nlab_document("pages/reuse/content.md", "# Reuse\n\nBody.\n")
    [base] = build_external_source_chunks(document)
    chunks = (
        replace(base, chunk_key="one", model_text="first"),
        replace(base, chunk_key="two", model_text="second", is_oversized=True),
        replace(base, chunk_key="three", model_text="third"),
    )
    runtime = _EmbeddingRuntime(3)
    batch_boundaries = 0
    first_reusable = (1.0, 1.0, 1.0)
    third_reusable = (3.0, 3.0, 3.0)

    async def between_batches() -> None:
        nonlocal batch_boundaries
        batch_boundaries += 1

    prepared = await prepare_external_source_document(
        document,
        chunks,
        embedding_runtime=runtime,
        settings=settings,
        index_fingerprint="test-index",
        reusable_embeddings=(first_reusable, None, third_reusable),
        between_batches=between_batches,
    )

    assert runtime.calls == [(["second"], 1)]
    assert batch_boundaries == 1
    assert prepared.embeddings == (
        (1.0, 1.0, 1.0),
        (10.0, 10.0, 10.0),
        (3.0, 3.0, 3.0),
    )
    assert prepared.vectors_reused == 2
    assert prepared.vectors_computed == 1
    assert prepared.embeddings[0] is first_reusable
    assert prepared.embeddings[2] is third_reusable


async def test_prepare_document_rejects_invalid_reusable_vector_before_inference() -> (
    None
):
    settings = Settings(_env_file=None, pgvector_dimensions=3)
    document = parse_nlab_document("pages/reuse/content.md", "Reusable body.\n")
    chunks = build_external_source_chunks(document)
    runtime = _EmbeddingRuntime(3)

    with pytest.raises(ValueError, match="wrong count or dimensions"):
        await prepare_external_source_document(
            document,
            chunks,
            embedding_runtime=runtime,
            settings=settings,
            index_fingerprint="test-index",
            reusable_embeddings=((1.0, 2.0),),
        )

    assert runtime.calls == []


async def test_prepare_documents_batches_missing_vectors_and_isolates_oversized() -> (
    None
):
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=3,
        embedding_batch_size=4,
    )
    first = parse_nlab_document("pages/first/content.md", "First body.\n")
    second = parse_nlab_document("pages/second/content.md", "Second body.\n")
    third = parse_nlab_document("pages/third/content.md", "Third body.\n")
    [first_base] = build_external_source_chunks(first)
    [second_base] = build_external_source_chunks(second)
    [third_base] = build_external_source_chunks(third)
    preparations = (
        ExternalSourceDocumentPreparation(
            document=first,
            chunks=(
                replace(first_base, chunk_key="first-new", model_text="first-new"),
                replace(first_base, chunk_key="first-old", model_text="first-old"),
            ),
            index_fingerprint="test-index",
            reusable_embeddings=(None, (1.0, 1.0, 1.0)),
        ),
        ExternalSourceDocumentPreparation(
            document=second,
            chunks=(
                replace(
                    second_base,
                    chunk_key="second-large",
                    model_text="second-large",
                    is_oversized=True,
                ),
                replace(
                    second_base, chunk_key="second-normal", model_text="second-normal"
                ),
            ),
            index_fingerprint="test-index",
        ),
        ExternalSourceDocumentPreparation(
            document=third,
            chunks=(third_base,),
            index_fingerprint="test-index",
            reusable_embeddings=((3.0, 3.0, 3.0),),
        ),
    )
    runtime = _EmbeddingRuntime(3)
    batch_boundaries = 0

    async def between_batches() -> None:
        nonlocal batch_boundaries
        batch_boundaries += 1

    result = await prepare_external_source_documents(
        preparations,
        embedding_runtime=runtime,
        settings=settings,
        between_batches=between_batches,
    )

    assert runtime.calls == [
        (["first-new", "second-normal"], 4),
        (["second-large"], 1),
    ]
    assert batch_boundaries == 2
    assert result.documents[0].embeddings == (
        (10.0, 10.0, 10.0),
        (1.0, 1.0, 1.0),
    )
    assert result.documents[1].embeddings == (
        (10.0, 10.0, 10.0),
        (11.0, 11.0, 11.0),
    )
    assert result.documents[2].embeddings == ((3.0, 3.0, 3.0),)
    assert [document.vectors_reused for document in result.documents] == [1, 0, 1]
    assert [document.vectors_computed for document in result.documents] == [1, 2, 0]
    assert result.diagnostics.inference_call_count == 2
    assert result.diagnostics.requested_vector_count == 3
    assert result.diagnostics.effective_batch_sizes == (2, 1)
    assert result.diagnostics.oversized_single_item_batches == 1


async def test_prepare_documents_with_complete_reuse_skips_runtime() -> None:
    settings = Settings(_env_file=None, pgvector_dimensions=3)
    document = parse_nlab_document("pages/reused/content.md", "Reused body.\n")
    chunks = build_external_source_chunks(document)
    runtime = _EmbeddingRuntime(3)

    result = await prepare_external_source_documents(
        (
            ExternalSourceDocumentPreparation(
                document=document,
                chunks=chunks,
                index_fingerprint="test-index",
                reusable_embeddings=tuple((2.0, 2.0, 2.0) for _chunk in chunks),
            ),
        ),
        embedding_runtime=runtime,
        settings=settings,
    )

    assert runtime.calls == []
    assert result.documents[0].vectors_reused == len(chunks)
    assert result.documents[0].vectors_computed == 0
    assert result.diagnostics.inference_call_count == 0
    assert result.diagnostics.requested_vector_count == 0
    assert result.diagnostics.effective_batch_sizes == ()


@pytest.mark.parametrize(
    "bounds",
    [
        ExternalSourcePreparationGroupBounds(2, 1_000, 100, 100_000),
        ExternalSourcePreparationGroupBounds(100, 8, 100, 100_000),
        ExternalSourcePreparationGroupBounds(100, 1_000, 2, 100_000),
        ExternalSourcePreparationGroupBounds(100, 1_000, 100, 640),
    ],
)
def test_preparation_group_admission_splits_deterministically_at_each_bound(
    bounds: ExternalSourcePreparationGroupBounds,
) -> None:
    preparations = []
    for index in range(4):
        document = parse_nlab_document(
            f"pages/{index}/content.md", f"Document {index}.\n"
        )
        [chunk] = build_external_source_chunks(document)
        preparations.append(
            ExternalSourceDocumentPreparation(
                document=document,
                chunks=(replace(chunk, model_text=f"new{index}"),),
                index_fingerprint="test-index",
            )
        )

    groups: list[tuple[ExternalSourceDocumentPreparation, ...]] = []
    current: tuple[ExternalSourceDocumentPreparation, ...] = ()
    for preparation in preparations:
        admission = external_source_preparation_group_admission(
            current,
            preparation,
            bounds=bounds,
            vector_dimensions=3,
        )
        if admission.flush_before:
            groups.append(current)
            current = ()
            admission = external_source_preparation_group_admission(
                current,
                preparation,
                bounds=bounds,
                vector_dimensions=3,
            )
        assert admission.admitted
        assert not admission.isolated_over_target
        current = (*current, preparation)
    groups.append(current)

    assert [
        [preparation.document.source_key for preparation in group] for group in groups
    ] == [
        ["pages/0/content.md", "pages/1/content.md"],
        ["pages/2/content.md", "pages/3/content.md"],
    ]


def test_preparation_group_isolates_over_target_document_between_neighbors() -> None:
    large = parse_nlab_document("pages/large/content.md", "Large.\n")
    before = parse_nlab_document("pages/before/content.md", "Before.\n")
    after = parse_nlab_document("pages/after/content.md", "After.\n")
    [large_chunk] = build_external_source_chunks(large)
    [before_chunk] = build_external_source_chunks(before)
    [after_chunk] = build_external_source_chunks(after)
    large_chunks = (
        replace(large_chunk, chunk_key="large-0", model_text="oversized-input"),
        replace(large_chunk, chunk_key="large-1", model_text="also-oversized"),
    )
    preparations = (
        ExternalSourceDocumentPreparation(
            document=before,
            chunks=(replace(before_chunk, model_text="ok"),),
            index_fingerprint="test-index",
        ),
        ExternalSourceDocumentPreparation(
            document=large,
            chunks=large_chunks,
            index_fingerprint="test-index",
            retained_stored_vector_count=1,
        ),
        ExternalSourceDocumentPreparation(
            document=after,
            chunks=(replace(after_chunk, model_text="ok"),),
            index_fingerprint="test-index",
        ),
    )
    bounds = ExternalSourcePreparationGroupBounds(10, 20, 1, 700)

    boundary = external_source_preparation_group_admission(
        (preparations[0],),
        preparations[1],
        bounds=bounds,
        vector_dimensions=3,
    )
    isolated = external_source_preparation_group_admission(
        (), preparations[1], bounds=bounds, vector_dimensions=3
    )
    following = external_source_preparation_group_admission(
        (preparations[1],),
        preparations[2],
        bounds=bounds,
        vector_dimensions=3,
    )

    assert boundary.flush_before
    assert not boundary.admitted
    assert isolated.admitted
    assert isolated.isolated_over_target
    assert isolated.exceeded_categories == (
        "input_chars",
        "missing_chunks",
        "vector_bytes",
    )
    assert isolated.resources.estimated_vector_bytes == 960
    assert following.flush_before


def test_preparation_group_resources_account_for_all_retained_vector_sets() -> None:
    document = parse_nlab_document("pages/vectors/content.md", "Vectors.\n")
    [chunk] = build_external_source_chunks(document)
    chunks = (
        replace(chunk, chunk_key="reused", model_text="reused"),
        replace(chunk, chunk_key="missing", model_text="missing"),
    )
    preparation = ExternalSourceDocumentPreparation(
        document=document,
        chunks=chunks,
        index_fingerprint="test-index",
        reusable_embeddings=((1.0, 2.0, 3.0), None),
        retained_stored_vector_count=2,
    )

    resources = external_source_preparation_group_resources(
        (preparation,), vector_dimensions=3
    )

    # Two stored expectation vectors, two vectors in the largest locked ORM graph,
    # one prepared missing output, and one transient runtime result, each estimated
    # as (3 * 32) + 64 bytes. The reused prepared vector aliases its expectation.
    assert resources.estimated_vector_bytes == 960
    assert resources.documents == 1
    assert resources.input_chars == len("missing")
    assert resources.missing_chunks == 1


async def test_prepared_publication_loads_complete_document_graph_once(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = parse_nlab_document(
        "pages/one-load/content.md", "One publication load.\n", title="One load"
    )
    chunks = build_external_source_chunks(document)
    vectors = tuple((1.0,) * 1024 for _chunk in chunks)
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
        setting = await session.get(ExternalSourceSetting, "nlab")
        assert setting is not None
        lease_token = await ExternalSourceSyncStateService(session).acquire_lease(
            "nlab"
        )
        assert lease_token is not None
        await ExternalSourceRepository(session).replace_document(
            document,
            chunks,
            embeddings=vectors,
            content_hash="one-load-content",
            index_fingerprint="one-load-index",
        )
        await session.commit()
        preference_version = setting.preference_version

    async with session_factory() as session:
        existing = await session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == "nlab",
                ExternalSourceDocument.source_key == document.source_key,
            )
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        assert existing is not None
        expectation = external_source_publication_expectation(existing)
    assert expectation.stored_vector_count == len(chunks)
    prepared = PreparedExternalSourceDocument(
        document=document,
        chunks=chunks,
        embeddings=vectors,
        content_hash="one-load-content",
        index_fingerprint="one-load-index",
        vectors_reused=len(chunks),
    )

    original_load = ExternalSourceRepository.load_document_for_publication
    load_count = 0

    async def count_load(self, *args, **kwargs):
        nonlocal load_count
        load_count += 1
        return await original_load(self, *args, **kwargs)

    async def reject_second_reconciliation(*_args, **_kwargs):
        raise AssertionError("publisher must reconcile the already-loaded graph")

    monkeypatch.setattr(
        ExternalSourceRepository, "load_document_for_publication", count_load
    )
    monkeypatch.setattr(
        ExternalSourceRepository, "reconcile_document", reject_second_reconciliation
    )

    await publish_prepared_external_source_document(
        session_factory,
        prepared,
        source="nlab",
        lease_token=lease_token,
        preference_version=preference_version,
        expected_existing=expectation,
    )

    assert load_count == 1


async def test_publication_mutex_precedes_source_lease_row_lock(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = parse_nlab_document(
        "pages/ordered/content.md", "Ordered publication.\n", title="Ordered"
    )
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
        setting = await session.get(ExternalSourceSetting, "nlab")
        assert setting is not None
        lease_token = await ExternalSourceSyncStateService(session).acquire_lease(
            "nlab"
        )
        assert lease_token is not None
        await ExternalSourceRepository(session).replace_document(
            document, build_external_source_chunks(document)
        )
        await session.commit()
        preference_version = setting.preference_version

    statements: list[str] = []

    def record_statement(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        statements.append(" ".join(statement.casefold().split()))

    async with session_factory() as session:
        bind = session.get_bind()
    event.listen(bind, "before_cursor_execute", record_statement)
    try:
        await publish_external_source_projection_metadata(
            session_factory,
            document,
            source="nlab",
            lease_token=lease_token,
            preference_version=preference_version,
        )
    finally:
        event.remove(bind, "before_cursor_execute", record_statement)

    generation_lock = next(
        index
        for index, statement in enumerate(statements)
        if "from external_source_projection_generations" in statement
    )
    source_state_lock = next(
        index
        for index, statement in enumerate(statements)
        if "from external_source_sync_states" in statement
    )
    assert generation_lock < source_state_lock
