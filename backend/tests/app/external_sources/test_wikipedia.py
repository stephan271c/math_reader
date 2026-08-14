from base64 import urlsafe_b64encode
import json
import os

import pytest

from app.external_sources.wikipedia import (
    LibzimWikipediaBackend,
    LazyWikipediaZimAdapter,
    WikipediaHandleError,
    WikipediaZimError,
    WikipediaZimUnavailableError,
    WikipediaZimAdapter,
    ZimArticle,
    ZimSearchHit,
    _analyze_wikipedia_math,
    _bounded_window,
    canonical_wikipedia_url,
    wikipedia_math_is_complete,
)
from app.external_sources.html_markdown import html_to_markdown


class FakeZimBackend:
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
        search_chunk_chars=80,
        max_fetch_chars=25,
    )


def test_search_returns_resolved_identity_exact_chunk_and_canonical_url(
    adapter: WikipediaZimAdapter,
) -> None:
    results = adapter.search("fixture operation key", limit=50)

    assert len(results) == 1
    assert results[0].article_id == "wikipedia:A%2FZeta_widget_%28fixture%29"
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


def test_article_handles_survive_adapter_restart() -> None:
    first = WikipediaZimAdapter(FakeZimBackend())
    second = WikipediaZimAdapter(FakeZimBackend())

    article_id = first.search("group", limit=1)[0].article_id

    assert second.fetch(article_id, max_chars=100).title == "Zeta widget (fixture)"


@pytest.mark.parametrize(
    "article_id",
    [
        "wikipedia:https%3A%2F%2Fexample.com%2Farticle",
        "wikipedia:%2Fetc%2Fpasswd",
        "wikipedia:C%3A%5Csecret",
        "wikipedia:A%2F..%2Fsecret",
        "wikipedia:I%2Fimage.png",
        "wikipedia:_res_%2Fasset.css",
        "wikipedia:%",
        "wikipedia:%FF",
        "wikipedia:%41rticle",
    ],
)
def test_article_handles_reject_non_article_paths_and_malformed_encoding(
    adapter: WikipediaZimAdapter, article_id: str
) -> None:
    with pytest.raises(WikipediaHandleError):
        adapter.fetch(article_id)


def test_navigation_tokens_are_structurally_validated(
    adapter: WikipediaZimAdapter,
) -> None:
    article_id = adapter.search("group", limit=1)[0].article_id
    payload = json.dumps(
        {
            "k": "c",
            "o": -1,
            "p": "A/Zeta_widget_(fixture)",
            "s": None,
            "t": None,
            "v": 1,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    malformed_cursor = "wikipedia-cursor:" + urlsafe_b64encode(payload).rstrip(
        b"="
    ).decode("ascii")

    with pytest.raises(WikipediaHandleError, match="offset"):
        adapter.fetch(article_id, cursor=malformed_cursor)


def test_navigation_tokens_reject_non_base64_characters(
    adapter: WikipediaZimAdapter,
) -> None:
    article_id = adapter.search("group", limit=1)[0].article_id
    first = adapter.fetch(article_id, max_chars=5)
    assert first.next_cursor is not None

    with pytest.raises(WikipediaHandleError, match="length"):
        adapter.fetch(article_id, cursor=first.next_cursor + "$")


def test_cursor_reads_current_content_after_archive_changes(
    adapter: WikipediaZimAdapter,
) -> None:
    backend = adapter._backend
    assert isinstance(backend, FakeZimBackend)
    article_id = adapter.search("group", limit=1)[0].article_id
    first = adapter.fetch(article_id, max_chars=5)
    backend.articles["A/Zeta_widget_(fixture)"] = ZimArticle(
        path="A/Zeta_widget_(fixture)",
        title="Zeta widget (fixture)",
        html="<p>A grochanged current archive.</p>",
    )

    continued = adapter.fetch(article_id, cursor=first.next_cursor, max_chars=100)

    assert continued.content == "changed current archive."


def test_section_and_section_cursor_reject_reordered_heading(
    adapter: WikipediaZimAdapter,
) -> None:
    backend = adapter._backend
    assert isinstance(backend, FakeZimBackend)
    article_id = adapter.search("group", limit=1)[0].article_id
    article = adapter.fetch(article_id, max_chars=100)
    definition_id = article.sections[1].section_id
    definition = adapter.fetch(
        article_id,
        section_id=definition_id,
        max_chars=5,
    )
    assert definition.next_cursor is not None
    backend.articles["A/Zeta_widget_(fixture)"] = ZimArticle(
        path="A/Zeta_widget_(fixture)",
        title="Zeta widget (fixture)",
        html=(
            "<p>A group is a set with an operation.</p>"
            "<h2>Examples</h2><p>The integers form a group under addition.</p>"
            "<h2>Definition</h2>"
            "<p>The operation is associative and has an identity.</p>"
        ),
    )

    with pytest.raises(WikipediaHandleError, match="same article section"):
        adapter.fetch(article_id, section_id=definition_id)
    with pytest.raises(WikipediaHandleError, match="same article section"):
        adapter.fetch(article_id, cursor=definition.next_cursor)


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

    monkeypatch.setattr(
        "app.external_sources.wikipedia.importlib.import_module", unavailable
    )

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
    original_stat = archive.stat()
    opened: list[bytes] = []

    class Backend(FakeZimBackend):
        def __init__(self, path, *, max_article_bytes):
            super().__init__()
            opened.append(path.read_bytes())

    adapter = LazyWikipediaZimAdapter(
        archive,
        backend_factory=Backend,  # type: ignore[arg-type]
    )
    adapter.search("group")
    replacement = tmp_path / "replacement.zim"
    replacement.write_bytes(b"other")
    os.utime(
        replacement,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    replacement.replace(archive)
    replaced_stat = archive.stat()
    assert replaced_stat.st_size == original_stat.st_size
    assert replaced_stat.st_mtime_ns == original_stat.st_mtime_ns
    assert replaced_stat.st_ino != original_stat.st_ino
    adapter.search("group")

    assert opened == [b"first", b"other"]


def test_exact_title_search_ignores_head_title_and_returns_article_text() -> None:
    backend = FakeZimBackend()
    backend.articles["A/Zeta_widget_(fixture)"] = ZimArticle(
        path="A/Zeta_widget_(fixture)",
        title="Zeta widget (fixture)",
        html=(
            "<html><head><title>Zeta widget (fixture)</title></head><body>"
            "<h1>Zeta widget (fixture)</h1>"
            "<p>A group consists of a set and an associative binary operation.</p>"
            "</body></html>"
        ),
    )
    adapter = WikipediaZimAdapter(backend, search_chunk_chars=200)

    result = adapter.search("Zeta widget (fixture)", limit=1)[0]

    assert "associative binary operation" in result.chunk
    assert not result.chunk.startswith("Zeta widget (fixture)\n\n#")


def test_adapter_search_and_fetch_preserve_math_and_cursor_progress() -> None:
    backend = FakeZimBackend()
    article = ZimArticle(
        path="A/Zeta_widget_(fixture)",
        title="Zeta widget (fixture)",
        html=(
            "<p>$abcdefghij$ trailing paragraph with enough words.</p>"
            "<p>Display $$klmnopqrst$$ and raw "
            "<math><mi>uvwxyz</mi></math> remain complete.</p>"
        ),
    )
    backend.articles[article.path] = article
    adapter = WikipediaZimAdapter(
        backend,
        search_chunk_chars=5,
        max_fetch_chars=5,
    )

    result = adapter.search("abcdefghij", limit=1)[0]
    assert result.chunk == "$abcdefghij$"
    assert wikipedia_math_is_complete(result.chunk)

    pages: list[str] = []
    seen_cursors: set[str] = set()
    cursor: str | None = None
    while True:
        fetched = adapter.fetch(result.article_id, cursor=cursor, max_chars=5)
        assert fetched.content
        assert wikipedia_math_is_complete(fetched.content)
        pages.append(fetched.content)
        cursor = fetched.next_cursor
        if cursor is None:
            break
        assert cursor not in seen_cursors
        seen_cursors.add(cursor)

    assert "".join(pages) == html_to_markdown(article.html).markdown


@pytest.mark.parametrize(
    "atom",
    [
        "$abcdefghij$",
        "$$abcdefghij$$",
        r"\(abcdefghij\)",
        r"\[abcdefghij\]",
        "<math><mi>abcdefghij</mi></math>",
    ],
)
def test_bounded_window_never_splits_supported_math(atom: str) -> None:
    text = atom + " trailing words"

    content, offset = _bounded_window(text, offset=0, max_chars=5, hard_max_chars=100)

    assert content == atom
    assert offset == len(atom)
    assert wikipedia_math_is_complete(content)


@pytest.mark.parametrize(
    ("text", "expected_spans", "expected_complete"),
    [
        ("ordinary text", (), True),
        ("$x$", ((0, 3),), True),
        ("$$x$$", ((0, 5),), True),
        (r"\(x\) and \[y\]", ((0, 5), (10, 15)), True),
        ("$a$$$b$$", ((0, 3), (3, 8)), True),
        (r"\$escaped\$ and $x$", ((16, 19),), True),
        (
            '<MATH display="block"><mi>x</mi></MATH>',
            ((0, 39),),
            True,
        ),
        ("<mathematics>not math</mathematics>", (), True),
    ],
)
def test_math_analysis_owns_protected_spans_and_completeness(
    text: str,
    expected_spans: tuple[tuple[int, int], ...],
    expected_complete: bool,
) -> None:
    analysis = _analyze_wikipedia_math(text)

    assert analysis.protected_spans == expected_spans
    assert analysis.is_complete is expected_complete
    assert wikipedia_math_is_complete(text) is analysis.is_complete
    for span_start, span_end in expected_spans:
        _, window_end = _bounded_window(
            text,
            offset=span_start,
            max_chars=1,
            hard_max_chars=max(100, len(text)),
        )
        assert window_end == span_end


@pytest.mark.parametrize(
    ("text", "expected_spans"),
    [
        ("orphan </math> then $x$", ((20, 23),)),
        (r"orphan \) then $x$", ((15, 18),)),
        (r"orphan \] then $x$", ((15, 18),)),
        ("<math>unclosed then $x$", ((20, 23),)),
        (r"\(unclosed then $x$", ((16, 19),)),
        (r"\[unclosed then $x$", ((16, 19),)),
        ("$unclosed", ()),
        ("$$unclosed", ()),
    ],
)
def test_math_analysis_reports_malformed_input_but_keeps_later_valid_spans(
    text: str,
    expected_spans: tuple[tuple[int, int], ...],
) -> None:
    analysis = _analyze_wikipedia_math(text)

    assert analysis.protected_spans == expected_spans
    assert analysis.is_complete is False
    assert wikipedia_math_is_complete(text) is False


def test_bounded_window_prefers_paragraph_and_continues_exactly() -> None:
    text = "First paragraph.\n\nSecond paragraph has more words."

    first, offset = _bounded_window(text, offset=0, max_chars=25, hard_max_chars=100)
    second, final_offset = _bounded_window(
        text, offset=offset, max_chars=25, hard_max_chars=100
    )
    third, final_offset = _bounded_window(
        text, offset=final_offset, max_chars=25, hard_max_chars=100
    )

    assert first == "First paragraph.\n\n"
    assert first + second + third == text
    assert final_offset == len(text)


def test_bounded_window_rejects_math_over_hard_cap() -> None:
    with pytest.raises(WikipediaZimError, match="hard window"):
        _bounded_window(
            "$" + "x" * 100 + "$",
            offset=0,
            max_chars=5,
            hard_max_chars=20,
        )


@pytest.mark.parametrize(
    "content",
    [
        "orphan </math>",
        r"orphan \)",
        r"orphan \]",
        "$orphan",
        "$$orphan",
    ],
)
def test_math_completeness_rejects_unmatched_closing_or_opening_delimiters(
    content: str,
) -> None:
    assert wikipedia_math_is_complete(content) is False
