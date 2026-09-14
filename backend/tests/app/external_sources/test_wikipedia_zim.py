from pathlib import Path
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pytest

from app.external_sources.wikipedia_zim import (
    KiwixWikipediaSnapshotProvider,
    LibzimWikipediaArchive,
    WikipediaArticleDescriptor,
    WikipediaArticleAdmissionError,
    WikipediaZimImportError,
)
from app.core.config import Settings


class _Item:
    def __init__(self, content: bytes, *, mimetype: str = "text/html") -> None:
        self.content = content
        self.size = len(content)
        self.mimetype = mimetype


class _Entry:
    def __init__(
        self,
        path: str,
        title: str,
        content: bytes,
        *,
        redirect: bool = False,
        mimetype: str = "text/html",
    ) -> None:
        self.path = path
        self.title = title
        self.is_redirect = redirect
        self._item = _Item(content, mimetype=mimetype)

    def get_item(self) -> _Item:
        return self._item


class _Archive:
    has_new_namespace_scheme = True

    def __init__(self, _path: Path) -> None:
        self.entries = (
            _Entry("Zeta_widget_(fixture)", "Zeta widget", b"<p>A zeta widget.</p>"),
            _Entry("Redirect", "Redirect", b"", redirect=True),
            _Entry("I/image.png", "Image", b"png", mimetype="image/png"),
            _Entry("Category:Zeta_widgets", "Category", b"<p>Category.</p>"),
            _Entry("Special:RecentChanges", "Special", b"<p>Special.</p>"),
            _Entry(
                "www.wikipedia.org/wiki/Zeta_widget",
                "URL-shaped",
                b"<p>URL-shaped.</p>",
            ),
            _Entry("Bidi\u202eoverride", "Bidi", b"<p>Bidi.</p>"),
            _Entry("Not_html", "Not HTML", b"png", mimetype="image/png"),
            _Entry(
                "Lambda_widget_(fixture)",
                "Lambda widget",
                b"<p>A lambda widget.</p>",
            ),
        )
        self.entry_count = len(self.entries)

    def check(self) -> bool:
        return True

    def _get_entry_by_id(self, index: int) -> _Entry:
        return self.entries[index]

    def get_entry_by_path(self, path: str) -> _Entry:
        return next(entry for entry in self.entries if entry.path == path)


class _BrokenArchive(_Archive):
    def _get_entry_by_id(self, index: int) -> _Entry:
        if index == 1:
            raise RuntimeError("corrupt directory")
        return super()._get_entry_by_id(index)


def test_worker_reader_enumerates_only_stable_article_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_path = tmp_path / "fixture.zim"
    archive_path.write_bytes(b"fixture")
    monkeypatch.setattr(
        "app.external_sources.wikipedia_zim.importlib.import_module",
        lambda name: SimpleNamespace(Archive=_Archive),
    )

    reader = LibzimWikipediaArchive(archive_path)

    assert [(item.path, item.title) for item in reader.article_descriptors()] == [
        ("Lambda_widget_(fixture)", "Lambda widget"),
        ("Zeta_widget_(fixture)", "Zeta widget"),
    ]
    assert reader.get_article("Zeta_widget_(fixture)").html == "<p>A zeta widget.</p>"
    with pytest.raises(WikipediaArticleAdmissionError, match="not HTML"):
        reader.get_article("Not_html")


def test_worker_reader_normalizes_legacy_article_namespaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class LegacyArchive(_Archive):
        has_new_namespace_scheme = False

        def __init__(self, _path: Path) -> None:
            self.entries = (
                _Entry(
                    "A/Zeta_widget_(fixture)",
                    "Zeta widget",
                    b"<p>A zeta widget.</p>",
                ),
            )
            self.entry_count = len(self.entries)

        def get_entry_by_path(self, path: str) -> _Entry:
            assert path == "A/Zeta_widget_(fixture)"
            return self.entries[0]

    archive_path = tmp_path / "fixture.zim"
    archive_path.write_bytes(b"fixture")
    monkeypatch.setattr(
        "app.external_sources.wikipedia_zim.importlib.import_module",
        lambda name: SimpleNamespace(Archive=LegacyArchive),
    )

    reader = LibzimWikipediaArchive(archive_path)

    assert reader.article_descriptors() == (
        WikipediaArticleDescriptor(path="Zeta_widget_(fixture)", title="Zeta widget"),
    )
    assert reader.get_article("Zeta_widget_(fixture)").path == "Zeta_widget_(fixture)"


def test_worker_reader_fails_without_libzim_only_when_constructed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_path = tmp_path / "fixture.zim"
    archive_path.write_bytes(b"fixture")

    def unavailable(_name: str):
        raise ImportError("libzim")

    monkeypatch.setattr(
        "app.external_sources.wikipedia_zim.importlib.import_module", unavailable
    )

    with pytest.raises(WikipediaZimImportError, match="worker requires python-libzim"):
        LibzimWikipediaArchive(archive_path)


def test_worker_reader_aborts_instead_of_hiding_enumeration_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_path = tmp_path / "fixture.zim"
    archive_path.write_bytes(b"fixture")
    monkeypatch.setattr(
        "app.external_sources.wikipedia_zim.importlib.import_module",
        lambda name: SimpleNamespace(Archive=_BrokenArchive),
    )

    reader = LibzimWikipediaArchive(archive_path)

    with pytest.raises(WikipediaZimImportError, match="entry 1"):
        reader.article_descriptors()


def test_snapshot_provider_downloads_verified_cache_then_reuses_checkpoint(
    tmp_path: Path,
) -> None:
    archive = b"verified-zim"
    digest = sha256(archive).hexdigest()
    filename = "wikipedia_en_mathematics_nopic_2026-06.zim"
    listing = f'<a href="{filename}">snapshot</a>'.encode()
    metadata = f"""<?xml version="1.0"?>
    <metalink xmlns="urn:ietf:params:xml:ns:metalink">
      <file name="{filename}">
        <size>{len(archive)}</size>
        <hash type="sha-256">{digest}</hash>
        <url>https://mirror.example/{filename}</url>
      </file>
    </metalink>""".encode()
    downloads: list[str] = []

    def opener(url: str) -> BytesIO:
        downloads.append(url)
        if url.endswith("/wikipedia/"):
            return BytesIO(listing)
        if url.endswith(".meta4"):
            return BytesIO(metadata)
        return BytesIO(archive)

    opened: list[bytes] = []

    class Reader:
        def __init__(self, path: Path) -> None:
            opened.append(path.read_bytes())

        def article_descriptors(self) -> tuple[WikipediaArticleDescriptor, ...]:
            return ()

        def get_article(self, path: str):
            raise KeyError(path)

    destination = tmp_path / "cache" / "wikipedia.zim"
    destination.parent.mkdir()
    stale_candidate = destination.parent / ".wikipedia.zim.candidate.old.zim"
    stale_partial = (
        destination.parent / "..wikipedia.zim.candidate.old.zim.download.partial"
    )
    unrelated = destination.parent / ".unrelated.partial"
    for path in (stale_candidate, stale_partial, unrelated):
        path.write_bytes(b"stale")
    provider = KiwixWikipediaSnapshotProvider(
        Settings(
            _env_file=None,
            external_source_wikipedia_zim_path=destination,
            external_source_wikipedia_index_url=(
                "https://download.example/zim/wikipedia/"
            ),
        ),
        opener=opener,
        reader_factory=Reader,
    )

    first = provider.prepare(None)
    assert not destination.exists()
    assert first.retained_archive_path.read_bytes() == archive
    first.cleanup()
    # Interrupted indexing retains this verified candidate even though the
    # completed database checkpoint has not advanced.
    assert first.retained_archive_path.is_file()
    recovered = provider.prepare(None)
    assert recovered.retained_archive_path == first.retained_archive_path
    recovered.promote()
    first.cleanup()
    # Also recover a crash between archive promotion and database success.
    second = provider.prepare(None)

    assert first.checkpoint == second.checkpoint == digest
    assert destination.read_bytes() == archive
    assert downloads.count(f"https://mirror.example/{filename}") == 1
    assert opened == [archive, archive, archive, archive]
    assert not list(
        destination.parent.glob("..wikipedia.zim.candidate.*.zim.*.partial")
    )
    assert not list(destination.parent.glob("*.candidate.*.zim"))
    assert unrelated.read_bytes() == b"stale"
