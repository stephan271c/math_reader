"""Real PostgreSQL lexical, scope, pagination, and stale-source contracts."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import text

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact, DocumentSearchMetadata
from app.projects.document_search import search_project_documents
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository

pytestmark = pytest.mark.postgres


async def _document(
    session,
    project,
    *,
    title,
    filename=None,
    concepts=(),
    extracted_title=None,
    metadata_status="succeeded",
    position=0,
):
    document = Document(
        title=title,
        original_filename=filename or title + ".pdf",
        status=DocumentStatus.ocr_ready,
    )
    session.add(document)
    await session.flush()
    session.add_all(
        [
            DocumentArtifact(
                document_id=document.id, ocr_revision=1, ocr_markdown="source"
            ),
            ProjectDocument(
                project_id=project.id,
                original_filename=document.original_filename,
                document_id=document.id,
                created_at=datetime(2026, 1, 1, tzinfo=UTC)
                + timedelta(seconds=position),
            ),
        ]
    )
    if extracted_title or concepts or metadata_status != "succeeded":
        session.add(
            DocumentSearchMetadata(
                document_id=document.id,
                source_revision=1,
                source_generation_id=document.pipeline_generation_id,
                status=metadata_status,
                lease_expires_at=datetime.now(UTC) + timedelta(minutes=5)
                if metadata_status in {"pending", "running"}
                else None,
                extracted_title=extracted_title,
                concepts=list(concepts),
                key_terms=[],
            )
        )
    await session.flush()
    return document


async def _search(session, project, query, *, limit=30, cursor=None):
    return await search_project_documents(
        session, project_id=project.id, query=query, limit=limit, cursor=cursor
    )


async def test_metadata_search_finds_unloaded_document_and_old_filename_with_scope(
    postgres_session_factory,
):
    async with postgres_session_factory() as session:
        project, other = (
            Project(name="Metadata search"),
            Project(name="Other metadata search"),
        )
        session.add_all([project, other])
        await session.flush()
        paper = await _document(
            session,
            project,
            title="1234.56789v2.pdf",
            filename="1234.56789v2.pdf",
            extracted_title="A Category Theory Primer",
            concepts=["Yoneda lemma", "∞-categories", "Hölder continuity"],
        )
        await _document(
            session, other, title="A Category Theory Primer", concepts=["Yoneda lemma"]
        )
        for index in range(55):
            await _document(
                session, project, title=f"Recent unrelated {index}", position=index + 1
            )
        initial_page, _ = await ProjectsRepository(session).list_document_summaries(
            project.id, cursor=None, limit=50
        )
        assert paper.id not in {row.id for row in initial_page}
        for query in [
            "category theo",
            "yoneda lem",
            "1234.56789v2.pdf",
            "1234.56789v2",
            "HÖLDER contin",
            "∞-categor",
        ]:
            results, _ = await _search(session, project, query)
            assert [row.id for row, _, _ in results] == [paper.id]
        assert (await _search(session, project, "oneda"))[0] == []
        assert (await _search(session, project, "category impossible"))[0] == []
        assert (await _search(session, project, "!!!"))[0] == []
        assert (await _search(session, project, "category | impossible"))[0] == []


async def test_filename_discovery_retains_unicode_case_and_word_normalization(
    postgres_session_factory,
):
    async with postgres_session_factory() as session:
        project = Project(name="Unicode filename discovery")
        session.add(project)
        await session.flush()
        paper = await _document(
            session,
            project,
            title="Paper",
            filename="HÖLDER-notes (2).pdf",
        )
        for query in ("hölder", "hölder notes", "hölder-notes (2).pdf"):
            rows, _ = await _search(session, project, query)
            assert [row.id for row, _, _ in rows] == [paper.id]


async def test_exact_title_ranking_and_stable_keyset_paging(postgres_session_factory):
    async with postgres_session_factory() as session:
        project = Project(name="Ranking")
        session.add(project)
        await session.flush()
        concepts = await _document(
            session, project, title="Notes", concepts=["Category Theory"], position=10
        )
        title = await _document(
            session, project, title="Advanced Category Theory", position=10
        )
        exact = await _document(session, project, title="Category Theory", position=1)
        first, cursor = await _search(session, project, "category theory", limit=1)
        assert [row.id for row, _, _ in first] == [exact.id]
        second, cursor2 = await _search(
            session, project, "category theory", limit=1, cursor=cursor
        )
        assert [row.id for row, _, _ in second] == [title.id]
        third, final = await _search(
            session, project, "category theory", limit=1, cursor=cursor2
        )
        assert [row.id for row, _, _ in third] == [concepts.id]
        assert final is None
        with pytest.raises(ValueError, match="cursor"):
            await _search(session, project, "category", cursor=cursor)
        recent, recent_cursor = await _search(session, project, "", limit=2)
        rest, _ = await _search(session, project, "", limit=2, cursor=recent_cursor)
        assert [row.id for row, _, _ in recent + rest] == sorted(
            [title.id, concepts.id], reverse=True
        ) + [exact.id]


async def test_obsolete_metadata_is_excluded_and_pending_failed_keep_names(
    postgres_session_factory,
):
    async with postgres_session_factory() as session:
        project = Project(name="Generations")
        session.add(project)
        await session.flush()
        obsolete = await _document(
            session, project, title="Old file", concepts=["Obsolete topology"]
        )
        old_generation = await _document(
            session, project, title="Previous run", concepts=["Obsolete topology"]
        )
        pending = await _document(
            session, project, title="Pending manuscript", metadata_status="pending"
        )
        failed = await _document(
            session,
            project,
            title="Failed manuscript",
            concepts=["Unsupported topology"],
            metadata_status="failed",
        )
        artifact = await session.get(DocumentArtifact, obsolete.id)
        artifact.ocr_revision = 2
        old_generation.pipeline_generation_id = uuid4()
        await session.flush()
        assert (await _search(session, project, "topology"))[0] == []
        results, _ = await _search(session, project, "manu")
        assert {row.id: row.metadata_status for row, _, _ in results} == {
            pending.id: "pending",
            failed.id: "failed",
        }
        states = await ProjectsRepository(session).get_document_statuses(
            project.id, [obsolete.id, pending.id, failed.id]
        )
        assert [(row.title, row.metadata_status) for row in states] == [
            ("Old file", None),
            ("Pending manuscript", "pending"),
            ("Failed manuscript", "failed"),
        ]


async def test_search_indexes_match_native_expressions_and_are_usable(
    postgres_session_factory,
):
    async with postgres_session_factory() as session:
        indexes = dict(
            (
                await session.execute(
                    text(
                        "SELECT indexname,indexdef FROM pg_indexes WHERE indexname IN ('ix_documents_identity_simple_fts_gin','ix_document_search_metadata_simple_fts_gin')"
                    )
                )
            ).all()
        )
        assert len(indexes) == 2
        for definition in indexes.values():
            assert "USING gin" in definition
            assert "to_tsvector('simple'::regconfig" in definition
            assert "[^[:alnum:]]+" in definition
        await session.execute(text("SET LOCAL enable_seqscan = off"))
        for table, expression, index in [
            (
                "documents",
                "(title || ' ' || original_filename) COLLATE \"default\"",
                "ix_documents_identity_simple_fts_gin",
            ),
            (
                "document_search_metadata",
                "coalesce(extracted_title, '') || ' ' || key_terms::text || ' ' || concepts::text",
                "ix_document_search_metadata_simple_fts_gin",
            ),
        ]:
            plan = await session.scalar(
                text(
                    f"EXPLAIN (FORMAT JSON) SELECT * FROM {table} WHERE to_tsvector('simple', regexp_replace(lower({expression}), '[^[:alnum:]]+', ' ', 'g')) @@ to_tsquery('simple', :query)"
                ),
                {"query": "category:*"},
            )
            assert index in str(plan)


async def test_search_http_scope_contract_and_cursor_validation(
    client, session_factory
):
    async with session_factory() as session:
        project, other = Project(name="HTTP search"), Project(name="HTTP other")
        session.add_all([project, other])
        await session.flush()
        paper = await _document(
            session,
            project,
            title="First category theory",
            filename="1234.56789v2.pdf",
            concepts=["Yoneda lemma"],
        )
        await _document(session, project, title="Second category theory")
        await _document(session, other, title="Private category theory")
        await session.commit()
        project_id, other_id, document_id = project.id, other.id, paper.id
    response = await client.get(
        f"/api/v1/projects/{project_id}/documents/search", params={"q": "yoneda"}
    )
    assert response.status_code == 200
    result = response.json()
    assert result["items"][0]["id"] == str(document_id)
    assert result["items"][0]["original_filename"] == "1234.56789v2.pdf"
    assert result["items"][0]["metadata_status"] == "succeeded"
    assert result["items"][0]["processing_status"]["phase"] == "ocr"
    first = await client.get(
        f"/api/v1/projects/{project_id}/documents/search",
        params={"q": "category", "limit": 1},
    )
    cursor = first.json()["next_cursor"]
    assert cursor is not None
    cross_scope = await client.get(
        f"/api/v1/projects/{other_id}/documents/search",
        params={"q": "category", "cursor": cursor},
    )
    assert cross_scope.status_code == 422
    too_many = await client.get(
        f"/api/v1/projects/{project_id}/documents/search", params={"limit": 101}
    )
    assert too_many.status_code == 422
    missing = await client.get(f"/api/v1/projects/{uuid4()}/documents/search")
    assert missing.status_code == 404


async def test_expired_metadata_lease_exposes_retry_without_changing_ownership(
    postgres_session_factory,
):
    async with postgres_session_factory() as session:
        project = Project(name="Interrupted metadata")
        session.add(project)
        await session.flush()
        document_ids = []
        expected = {}
        expired = datetime.now(UTC) - timedelta(minutes=1)
        live = datetime.now(UTC) + timedelta(minutes=5)
        for state, lease, exposed in [
            ("pending", None, "failed"),
            ("running", expired, "failed"),
            ("pending", expired, "failed"),
            ("running", None, "failed"),
            ("pending", live, "pending"),
            ("running", live, "running"),
            ("succeeded", None, "succeeded"),
        ]:
            document = await _document(
                session,
                project,
                title=f"Metadata lease {len(document_ids)}",
                metadata_status=state,
                extracted_title="Supported title" if state == "succeeded" else None,
            )
            metadata = await session.get(DocumentSearchMetadata, document.id)
            metadata.lease_expires_at = lease
            metadata.attempt_id = uuid4()
            document_ids.append(document.id)
            expected[document.id] = exposed
        await session.flush()
        repository = ProjectsRepository(session)
        statuses = await repository.get_document_statuses(project.id, document_ids)
        summaries = await repository.get_document_summaries(project.id, document_ids)
        listing, _ = await repository.list_document_summaries(
            project.id, cursor=None, limit=50
        )
        search, _ = await _search(session, project, "metadata lease")
        for rows in [statuses, summaries, listing, [row for row, _, _ in search]]:
            assert {row.id: row.metadata_status for row in rows} == expected
        # Reading a failed presentation must preserve ownership; explicit retry
        # remains responsible for replacing the task token.
        await session.refresh(
            await session.get(DocumentSearchMetadata, document_ids[0])
        )
        pending = await session.get(DocumentSearchMetadata, document_ids[0])
        running = await session.get(DocumentSearchMetadata, document_ids[1])
        assert pending.status == "pending"
        assert running.status == "running"
        assert pending.attempt_id is not None and running.attempt_id is not None
