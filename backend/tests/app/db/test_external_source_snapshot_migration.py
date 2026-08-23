from __future__ import annotations

import pytest

from tests.app.db.migration_test_support import load_migration_module


migration = load_migration_module("0084_external_source_snapshot.py")


@pytest.mark.parametrize("owner_source", ["stacks", "wikipedia", None])
def test_redirect_alias_requires_nlab_owner(owner_source: str | None) -> None:
    assert migration._nlab_alias_identity(owner_source, "Former title") is None
    assert migration._nlab_alias_identity("nlab", " Former title ") == "Former title"


def test_legacy_chunk_reference_projection_is_strict_and_compact() -> None:
    projected = migration._legacy_chunk_reference_identities(
        [
            {
                "source": "nlab",
                "article": "pages/target/content.md",
                "title": "Mutable copied title",
            },
            {
                "source": "stacks",
                "article": "fixture-algebra.tex",
                "title": "Algebra",
                "section_key": "tag:Z0AA",
            },
        ]
    )

    assert projected == {
        ("nlab", "pages/target/content.md", None),
        ("stacks", "fixture-algebra.tex", "tag:Z0AA"),
    }
    with pytest.raises(ValueError, match="invalid fields"):
        migration._legacy_chunk_reference_identities(
            [{"source": "nlab", "article": "target.md"}]
        )


def test_legacy_reference_authorities_must_match_before_compaction() -> None:
    occurrence_edges = {("nlab", "pages/target.md", None)}

    assert migration._reference_authorities_match(
        occurrence_edges, set(occurrence_edges)
    )
    assert not migration._reference_authorities_match(occurrence_edges, set())
    assert not migration._reference_authorities_match(
        occurrence_edges,
        {("nlab", "pages/different.md", None)},
    )


def test_legacy_embedding_fingerprint_is_not_promoted_to_runtime_fingerprint() -> None:
    embedding_only = "e" * 64
    projected = migration._legacy_index_fingerprint(
        migration.CURRENT_PARSER_VERSION,
        migration.CURRENT_CHUNKER_VERSION,
        embedding_only,
    )

    assert projected != embedding_only
    assert projected != migration._legacy_index_fingerprint(
        "stale-parser", migration.CURRENT_CHUNKER_VERSION, embedding_only
    )
