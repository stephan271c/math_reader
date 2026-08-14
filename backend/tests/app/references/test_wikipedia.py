from dataclasses import replace

import pytest

from app.references.wikipedia import (
    LibzimWikipediaBackend,
    LazyWikipediaZimAdapter,
    WikipediaArticleChangedError,
    WikipediaHandleError,
    WikipediaZimUnavailableError,
    WikipediaZimAdapter,
    ZimArticle,
    ZimSearchHit,
    canonical_wikipedia_url,
)


class FakeZimBackend:
    snapshot_id = "fixture-1"

    def __init__(self) -> None:
        self.articles = {
            "A/Zeta_widget_(fixture)": ZimArticle(
                path="A/Zeta_widget_(fixture)",
                title="Zeta widget (fixture)",
                html=(
                    "<p>A group is a set with an operation.</p>"
                    "<h2>Definition</h2><p>The operation is associative and has an identity.</p>"
                    "<h2>Examples</h2><p>The integers form a group under addition.</p>"
                ),
            ),
            "A/Redirect": ZimArticle(
                path="A/Zeta_widget_(fixture)",
                title="Zeta widget (fixture)",
                html="<p>redirect resolved content</p>",
            ),
        }
        self.search_limit: int | None = None

    def search(self, query: str, *, limit: int) -> tuple[ZimSearchHit, ...]:
        self.search_limit = limit
        return (
            ZimSearchHit(path="A/Zeta_widget_(fixture)", title="Group"),
            ZimSearchHit(path="A/Zeta_widget_(fixture)", title="duplicate"),
        )[:limit]

    def get_article(self, path: str) -> ZimArticle:
        return self.articles[path]


@pytest.fixture
def adapter() -> WikipediaZimAdapter:
    return WikipediaZimAdapter(
        FakeZimBackend(),
        handle_secret=b"fixture-secret-at-least-16-bytes",
        search_chunk_chars=80,
        max_fetch_chars=25,
    )


def test_search_returns_resolved_identity_exact_chunk_and_canonical_url(
    adapter: WikipediaZimAdapter,
) -> None:
    results = adapter.search("fixture operation key", limit=50)

    assert len(results) == 1
    assert results[0].article_id.startswith("wikipedia:")
    assert results[0].article_path == "A/Zeta_widget_(fixture)"
    assert "associative" in results[0].chunk
    assert len(results[0].chunk) <= 80
    assert results[0].canonical_url == (
        "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)"
    )


def test_fetch_paginates_every_character_and_exposes_section_handles(
    adapter: WikipediaZimAdapter,
) -> None:
    article_id = adapter.search("group", limit=1)[0].article_id
    first = adapter.fetch(article_id, max_chars=10)
    windows = [first.content]
    current = first
    while current.next_cursor is not None:
        current = adapter.fetch(article_id, cursor=current.next_cursor, max_chars=10)
        windows.append(current.content)

    complete = adapter.fetch(article_id, max_chars=25)
    cursor = complete.next_cursor
    expected = complete.content
    while cursor is not None:
        page = adapter.fetch(article_id, cursor=cursor, max_chars=25)
        expected += page.content
        cursor = page.next_cursor
    assert "".join(windows) == expected
    assert [section.title for section in first.sections] == [
        "Introduction",
        "Definition",
        "Examples",
    ]

    definition = adapter.fetch(
        article_id,
        section_id=first.sections[1].section_id,
        max_chars=25,
    )
    assert definition.content.startswith("## Definition")


def test_signed_handles_reject_tampering(adapter: WikipediaZimAdapter) -> None:
    article_id = adapter.search("group", limit=1)[0].article_id
    tampered = article_id[:-1] + ("A" if article_id[-1] != "A" else "B")

    with pytest.raises(WikipediaHandleError, match="signature"):
        adapter.fetch(tampered)


def test_signed_handles_reject_non_base64_characters(
    adapter: WikipediaZimAdapter,
) -> None:
    article_id = adapter.search("group", limit=1)[0].article_id

    with pytest.raises(WikipediaHandleError, match="length"):
        adapter.fetch(article_id + "$")


def test_cursor_rejects_content_changed_during_pagination(
    adapter: WikipediaZimAdapter,
) -> None:
    backend = adapter._backend
    assert isinstance(backend, FakeZimBackend)
    article_id = adapter.search("group", limit=1)[0].article_id
    first = adapter.fetch(article_id, max_chars=5)
    article = backend.articles["A/Zeta_widget_(fixture)"]
    backend.articles[article.path] = replace(
        article, html=article.html + "<p>changed</p>"
    )

    with pytest.raises(WikipediaArticleChangedError, match="changed"):
        adapter.fetch(article_id, cursor=first.next_cursor)


def test_inputs_and_public_url_are_strict(adapter: WikipediaZimAdapter) -> None:
    with pytest.raises(ValueError, match="query"):
        adapter.search("   ")
    with pytest.raises(ValueError, match="positive"):
        adapter.search("group", limit=0)
    with pytest.raises(Exception, match="path"):
        canonical_wikipedia_url("../secret")


def test_optional_libzim_dependency_fails_clearly(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = tmp_path / "fixture.zim"
    archive.write_bytes(b"fixture")

    def unavailable(name: str):
        raise ImportError(name)

    monkeypatch.setattr("app.references.wikipedia.importlib.import_module", unavailable)

    with pytest.raises(WikipediaZimUnavailableError, match="optional 'libzim'"):
        LibzimWikipediaBackend(archive)


def test_lazy_adapter_does_not_touch_missing_archive_until_requested(
    tmp_path,
) -> None:
    adapter = LazyWikipediaZimAdapter(tmp_path / "missing.zim")

    with pytest.raises(WikipediaZimUnavailableError, match="unavailable"):
        adapter.search("group")


def test_lazy_adapter_reopens_atomically_replaced_archive(tmp_path) -> None:
    archive = tmp_path / "wikipedia.zim"
    archive.write_bytes(b"first")
    opened: list[bytes] = []

    class Backend(FakeZimBackend):
        def __init__(self, path, *, max_article_bytes):
            super().__init__()
            opened.append(path.read_bytes())

    adapter = LazyWikipediaZimAdapter(
        archive,
        handle_secret=b"fixture-secret-at-least-16-bytes",
        backend_factory=Backend,  # type: ignore[arg-type]
    )
    adapter.search("group")
    replacement = tmp_path / "replacement.zim"
    replacement.write_bytes(b"second archive")
    replacement.replace(archive)
    adapter.search("group")

    assert opened == [b"first", b"second archive"]
