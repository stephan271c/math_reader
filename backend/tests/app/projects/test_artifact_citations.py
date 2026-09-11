"""Saved notes retain original citation evidence without owning a chat."""

from uuid import uuid4

import pytest

from app.chat.models import ChatThread
from app.projects.artifact_citations import (
    ArtifactCitationProvenance,
    ArtifactExternalEvidence,
    ArtifactRetrievalEvidence,
    ArtifactStatementEvidence,
)
from app.projects.artifacts import ProjectArtifactService
from app.projects.models import Project


def _pdf_evidence(document: str, kind: str = "retrieval"):
    source = {
        "citationId": f"{document}:chunk:chunk_001",
        "sourceRef": "D1:chunk_001",
        "documentId": document,
        "title": document,
        "target": {
            "kind": "lines",
            "regions": [{"page_index": 1, "bbox_2d": [10, 20, 30, 40]}],
        },
        "snippet": f"Original lemma from {document}.",
    }
    if kind == "statement":
        return ArtifactStatementEvidence.model_validate(
            {
                "source": {
                    **source,
                    "citationId": f"{document}:statement:1",
                    "statementIndex": 1,
                    "name": "Lemma 1",
                }
            }
        )
    return ArtifactRetrievalEvidence.model_validate(
        {
            "source": {
                **source,
                "chunkId": "chunk_001",
                "rank": 1,
                "score": 0.9,
                "markdownLocation": {
                    "start_line": 4,
                    "end_line": 5,
                    "start_offset": 12,
                    "end_offset": 30,
                },
            }
        }
    )


@pytest.mark.parametrize("kind", ["retrieval", "statement"])
def test_canonical_pdf_citations_survive_colliding_compact_aliases(kind):
    sources = (_pdf_evidence("paper-a", kind), _pdf_evidence("paper-b", kind))
    note = " and ".join(f"[source:{item.source.citation_id}]" for item in sources)
    saved = ArtifactCitationProvenance(sources=sources).referenced_by(note)
    assert saved.sources == sources
    public_sources = [
        part.data.sources[0] if part.type == "data-rag-sources" else part.data
        for part in saved.public_parts()
    ]
    assert [item.citation_id for item in public_sources] == [
        item.source.citation_id for item in sources
    ]
    assert [item.document_id for item in public_sources] == ["paper-a", "paper-b"]
    for source in public_sources:
        assert source.snippet == f"Original lemma from {source.document_id}."
        assert source.regions[0].page_index == 1
        assert source.regions[0].rect.x1 > source.regions[0].rect.x0
        assert source.regions[0].rect.y1 > source.regions[0].rect.y0


@pytest.mark.parametrize("kind", ["retrieval", "statement"])
def test_ambiguous_alias_retains_both_targets_alongside_an_unambiguous_citation(kind):
    first, second, third = (_pdf_evidence(name, kind) for name in ("a", "b", "c"))
    third = third.model_copy(
        update={"source": third.source.model_copy(update={"source_ref": "unique"})}
    )
    saved = ArtifactCitationProvenance(sources=(first, second, third)).referenced_by(
        f"[source:D1:chunk_001] [source:{third.source.citation_id}]"
    )
    rendered = saved.unambiguous_sources()
    # CitationIndex needs both candidates to reject the shared alias. It must
    # still receive the canonical citation and geometry of the independent one.
    assert [source.source.document_id for source in rendered] == ["a", "b", "c"]
    assert [source.source.source_ref for source in rendered].count("D1:chunk_001") == 2
    assert rendered[2].source == third.source


@pytest.mark.parametrize("kind", ["retrieval", "statement"])
def test_canonical_evidence_conflicts_are_retained_and_never_select_a_winner(kind):
    original = _pdf_evidence("paper", kind)
    changed = original.model_copy(
        update={
            "source": original.source.model_copy(
                update={"snippet": "Changed source text.", "source_ref": "new-alias"}
            )
        }
    )
    saved = ArtifactCitationProvenance(sources=(original,)).with_additional(
        ArtifactCitationProvenance(sources=(changed, original))
    )
    assert saved.sources == (original, changed)
    assert saved.referenced_by(f"[source:{original.source.citation_id}]") == saved
    assert saved.referenced_by("[source:new-alias]") == saved
    assert saved.unambiguous_sources() == ()
    assert saved.public_parts()[0].type == "data-citation-exclusions"
    assert saved.citation_exclusions().canonical_ids == (original.source.citation_id,)
    assert (
        saved.with_additional(ArtifactCitationProvenance(sources=(original,))) == saved
    )


@pytest.mark.parametrize("kind", ["retrieval", "statement"])
def test_repeated_canonical_evidence_preserves_each_observed_alias(kind):
    original = _pdf_evidence("paper", kind)
    renamed = original.model_copy(
        update={
            "source": original.source.model_copy(update={"source_ref": "new-alias"})
        }
    )
    saved = ArtifactCitationProvenance(sources=(original,)).with_additional(
        ArtifactCitationProvenance(sources=(renamed, original))
    )
    assert saved.sources == (original, renamed)
    assert saved.referenced_by("[source:new-alias]") == saved
    assert saved.unambiguous_sources() == (original, renamed)
    assert saved.referenced_by("No citations.").sources == ()


@pytest.mark.parametrize("kind", ["retrieval", "statement"])
def test_omitted_canonical_conflict_does_not_make_its_shared_alias_look_unique(kind):
    first, second = (_pdf_evidence(document, kind) for document in ("a", "b"))
    changed = first.model_copy(
        update={
            "source": first.source.model_copy(update={"snippet": "Changed evidence."})
        }
    )
    saved = ArtifactCitationProvenance(sources=(first, changed, second)).referenced_by(
        f"[source:D1:chunk_001] [source:{second.source.citation_id}]"
    )
    assert saved.unambiguous_sources() == (second,)
    parts = saved.public_parts()
    assert len(parts) == 2
    rendered = parts[0].data.sources[0] if kind == "retrieval" else parts[0].data
    assert rendered.citation_id == second.source.citation_id
    assert rendered.regions[0].rect.x1 > rendered.regions[0].rect.x0
    assert parts[1].type == "data-citation-exclusions"
    assert parts[1].data.canonical_ids == [first.source.citation_id]
    assert "D1:chunk_001" in parts[1].data.aliases
    if kind == "retrieval":
        assert "chunk_001" in parts[1].data.aliases


def test_alias_exclusion_preserves_the_same_spelling_as_another_canonical_id():
    first, second = _pdf_evidence("a"), _pdf_evidence("b")
    first = first.model_copy(
        update={
            "source": first.source.model_copy(
                update={"source_ref": second.source.citation_id}
            )
        }
    )
    changed = first.model_copy(
        update={
            "source": first.source.model_copy(update={"snippet": "Changed evidence."})
        }
    )
    provenance = ArtifactCitationProvenance(sources=(first, changed, second))
    assert provenance.unambiguous_sources() == (second,)
    exclusions = provenance.citation_exclusions()
    assert exclusions.canonical_ids == (first.source.citation_id,)
    assert second.source.citation_id in exclusions.aliases


@pytest.mark.parametrize("external_conflict", [False, True])
def test_external_alias_and_pdf_canonical_id_are_separate_identities(external_conflict):
    pdf = _pdf_evidence("paper")
    external = _provenance(pdf.source.citation_id, "Original external lemma.")
    provenance = ArtifactCitationProvenance(sources=(pdf,)).with_additional(external)
    if external_conflict:
        provenance = provenance.with_additional(
            _provenance(pdf.source.citation_id, "Changed external lemma.")
        )
    retained = provenance.referenced_by(f"[source:{pdf.source.citation_id}]")
    assert retained == provenance
    assert pdf in retained.unambiguous_sources()
    assert retained.citation_exclusions().canonical_ids == ()
    if external_conflict:
        assert pdf.source.citation_id in retained.citation_exclusions().aliases
    else:
        assert retained.unambiguous_sources() == (pdf, *external.sources)
        assert retained.citation_exclusions().aliases == ()


@pytest.mark.parametrize("kind", ["retrieval", "statement"])
async def test_saved_canonical_pdf_citations_survive_reload_edit_and_overwrite(
    session_factory, kind
):
    project_id = uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Canonical citations"))
    sources = (_pdf_evidence("paper-a", kind), _pdf_evidence("paper-b", kind))
    provenance = ArtifactCitationProvenance(sources=sources)
    references = [f"[source:{source.source.citation_id}]" for source in sources]
    service = ProjectArtifactService(session_factory)
    note = await service.write_file(
        project_id,
        "notes.md",
        f"Draft {references[0]} and {references[1]}",
        citation_provenance=provenance,
    )
    edited = await service.edit_file(project_id, "notes.md", "Draft", "Revised")
    reopened = await ProjectArtifactService(session_factory).read(project_id, note.id)
    assert reopened == edited
    assert reopened.citation_provenance == provenance
    assert reopened.citation_parts == provenance.public_parts()
    filtered = await service.edit_file(project_id, "notes.md", references[0], "")
    assert filtered.citation_provenance.sources == (sources[1],)
    overwritten = await service.write_file(
        project_id, "notes.md", references[0], citation_provenance=provenance
    )
    assert overwritten.id == note.id
    assert overwritten.citation_provenance.sources == (sources[0],)


def _provenance(reference: str, text: str) -> ArtifactCitationProvenance:
    return ArtifactCitationProvenance(
        sources=(
            ArtifactExternalEvidence.model_validate(
                {
                    "entry": {
                        "source": "wikipedia",
                        "article_id": reference,
                        "upstream_source_key": "A/Fixture",
                        "title": "Fixture",
                        "canonical_url": "https://en.wikipedia.org/wiki/Synthetic_fixture_entry",
                        "section_label_or_tag": None,
                        "exact_model_visible_text": text,
                        "canonical_text": text,
                        "display_markdown": text,
                        "result_kind": "fetch",
                        "source_ref": reference,
                        "start_offset": 4,
                        "end_offset": 4 + len(text),
                        "canonical_source_length": 100,
                    }
                }
            ),
        )
    )


async def test_saved_citations_survive_chat_deletion_and_edit_with_new_evidence(
    session_factory,
) -> None:
    project_id, chat_id = uuid4(), uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Durable citations"))
        await session.flush()
        session.add(ChatThread(id=chat_id, project_id=project_id, title="Origin"))

    first = _provenance("ext_001", "Original mathematical lemma.")
    second = _provenance("ext_002", "Second mathematical lemma.")
    service = ProjectArtifactService(session_factory)
    artifact = await service.write_file(
        project_id,
        "proof.md",
        "Generated explanation [source:ext_001].\nMore work.",
        citation_provenance=first,
    )
    async with session_factory.begin() as session:
        chat = await session.get(ChatThread, chat_id)
        await session.delete(chat)

    edited = await service.edit_file(
        project_id,
        "proof.md",
        "More work.",
        "Additional generated explanation [source:ext_002].",
        citation_provenance=second,
    )
    reopened = await ProjectArtifactService(session_factory).read(
        project_id, artifact.id
    )
    assert reopened.id == edited.id == artifact.id
    assert reopened.citation_provenance == first.with_additional(second)
    public = reopened.model_dump(mode="json", by_alias=True)
    assert "citation_provenance" not in public
    assert [
        part["data"]["entries"][0]["content"] for part in public["citation_parts"]
    ] == ["Original mathematical lemma.", "Second mathematical lemma."]
    assert all(
        "Generated explanation" not in part["data"]["entries"][0]["content"]
        for part in public["citation_parts"]
    )

    removed = await service.edit_file(project_id, "proof.md", "[source:ext_001]", "")
    assert removed.citation_provenance == second
    overwritten = await service.write_file(
        project_id, "proof.md", "Entirely new content."
    )
    assert overwritten.id == artifact.id
    assert overwritten.citation_provenance.sources == ()
    assert overwritten.citation_parts == ()


async def test_note_body_cannot_fabricate_missing_original_citation_evidence(
    session_factory,
) -> None:
    project_id = uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Unverified notes"))
    artifact = await ProjectArtifactService(session_factory).write_file(
        project_id,
        "notes.md",
        "Generated claim [source:ext_999].",
        citation_provenance=_provenance("ext_001", "Unrelated observed evidence."),
    )
    assert artifact.citation_provenance.sources == ()
    assert artifact.citation_parts == ()
