from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

from app.external_sources.wikipedia_update import (
    WikipediaArchiveUpdateError,
    discover_latest_wikipedia_metalink,
    load_wikipedia_archive_manifest,
    parse_wikipedia_metalink,
    update_wikipedia_archive,
)


def _metalink(
    archive: bytes, *, digest: str | None = None, size: int | None = None
) -> bytes:
    return f"""<?xml version="1.0"?>
    <metalink xmlns="urn:ietf:params:xml:ns:metalink">
      <file name="wikipedia_en_mathematics_nopic_2026-06.zim">
        <size>{len(archive) if size is None else size}</size>
        <hash type="sha-256">{digest or sha256(archive).hexdigest()}</hash>
        <url>https://mirror.example/wikipedia_en_mathematics_nopic_2026-06.zim</url>
      </file>
    </metalink>""".encode()


def test_parse_metalink_requires_expected_artifact_and_https() -> None:
    manifest = parse_wikipedia_metalink(_metalink(b"zim"))
    assert manifest.size == 3
    assert manifest.urls == (
        "https://mirror.example/wikipedia_en_mathematics_nopic_2026-06.zim",
    )

    invalid = _metalink(b"zim").replace(b"https://", b"http://")
    with pytest.raises(WikipediaArchiveUpdateError, match="HTTPS"):
        parse_wikipedia_metalink(invalid)


def test_discovery_selects_latest_dated_snapshot_and_loads_manifest_once() -> None:
    listing = b"""
      <a href="wikipedia_en_mathematics_nopic_2025-12.zim">old</a>
      <a href="wikipedia_en_mathematics_nopic_2026-06.zim">new</a>
      <a href="wikipedia_en_all_maxi_2026-07.zim">unadmitted</a>
    """
    metadata = _metalink(b"archive")
    calls: list[str] = []

    def opener(url: str) -> BytesIO:
        calls.append(url)
        return BytesIO(metadata if url.endswith(".meta4") else listing)

    metalink_url = discover_latest_wikipedia_metalink(
        "https://download.example/zim/wikipedia/", opener=opener
    )
    manifest = load_wikipedia_archive_manifest(metalink_url, opener=opener)

    assert metalink_url.endswith("/wikipedia_en_mathematics_nopic_2026-06.zim.meta4")
    assert manifest.sha256 == sha256(b"archive").hexdigest()
    assert calls == [
        "https://download.example/zim/wikipedia/",
        metalink_url,
    ]


def test_update_validates_staging_then_atomically_replaces(tmp_path: Path) -> None:
    archive = b"complete-zim-fixture"
    metadata = _metalink(archive)
    destination = tmp_path / "wikipedia.zim"
    destination.write_bytes(b"old")
    seen: list[bytes] = []

    def opener(url: str) -> BytesIO:
        return BytesIO(metadata if url.endswith(".meta4") else archive)

    result = update_wikipedia_archive(
        metalink_url="https://download.example/archive.meta4",
        destination=destination,
        opener=opener,
        validate_archive=lambda path: seen.append(path.read_bytes()),
        chunk_bytes=3,
    )

    assert seen == [archive]
    assert destination.read_bytes() == archive
    assert result.path == destination.resolve()
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (_metalink(b"new", digest="0" * 64), "SHA-256"),
        (_metalink(b"new", size=100), "size mismatch"),
    ],
)
def test_failed_verification_preserves_existing_archive(
    tmp_path: Path,
    metadata: bytes,
    message: str,
) -> None:
    destination = tmp_path / "wikipedia.zim"
    destination.write_bytes(b"old")

    def opener(url: str) -> BytesIO:
        return BytesIO(metadata if url.endswith(".meta4") else b"new")

    with pytest.raises(WikipediaArchiveUpdateError, match=message):
        update_wikipedia_archive(
            metalink_url="https://download.example/archive.meta4",
            destination=destination,
            opener=opener,
            validate_archive=lambda path: None,
        )

    assert destination.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.partial"))


def test_failed_archive_validation_preserves_existing_archive(tmp_path: Path) -> None:
    archive = b"new"
    metadata = _metalink(archive)
    destination = tmp_path / "wikipedia.zim"
    destination.write_bytes(b"old")

    def fail_validation(path: Path) -> None:
        raise ValueError("not a zim")

    with pytest.raises(WikipediaArchiveUpdateError, match="validation"):
        update_wikipedia_archive(
            metalink_url="https://download.example/archive.meta4",
            destination=destination,
            opener=lambda url: BytesIO(metadata if url.endswith(".meta4") else archive),
            validate_archive=fail_validation,
        )

    assert destination.read_bytes() == b"old"
