from __future__ import annotations

import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

import pytest
from app.external_sources.wikipedia_sample import (
    LocalWikipediaSampleProvider,
    WikipediaSampleArticle,
    WikipediaSampleManifest,
)


def write_sample(directory: Path, *, html: str = "<p>A zeta widget.</p>") -> None:
    data = html.encode()
    digest = sha256(data).hexdigest()
    directory.mkdir(exist_ok=True)
    (directory / f"{digest}.html.gz").write_bytes(gzip.compress(data))
    manifest = WikipediaSampleManifest(
        articles=(
            WikipediaSampleArticle(
                path="Zeta_widget_(fixture)",
                title="Zeta widget (fixture)",
                page_id=987_654_321,
                revision_id=123,
                html_sha256=digest,
                canonical_url="https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
                license_url="https://creativecommons.org/licenses/by-sa/4.0/",
            ),
        )
    )
    (directory / "manifest.json").write_text(manifest.model_dump_json())


def test_local_sample_is_reproducible_and_content_changes_advance_checkpoint(
    tmp_path: Path,
) -> None:
    write_sample(tmp_path)
    provider = LocalWikipediaSampleProvider(tmp_path)
    first = provider.prepare(None)
    repeated = provider.prepare(first.checkpoint)
    assert first.checkpoint == repeated.checkpoint
    assert [item.path for item in first.reader.article_descriptors()] == [
        "Zeta_widget_(fixture)"
    ]
    assert first.reader.get_article("Zeta_widget_(fixture)").html == (
        "<p>A zeta widget.</p>"
    )
    write_sample(tmp_path, html="<p>A zeta widget has a fixture key.</p>")
    assert provider.prepare(first.checkpoint).checkpoint != first.checkpoint


@pytest.mark.parametrize("damage", ["missing", "modified", "oversize"])
def test_sample_rejects_incomplete_or_corrupt_content_before_import(
    tmp_path: Path, damage: str
) -> None:
    write_sample(tmp_path)
    content = next(tmp_path.glob("*.html.gz"))
    if damage == "missing":
        content.unlink()
    else:
        content.write_bytes(
            gzip.compress(b"x" * (4_000_001 if damage == "oversize" else 1))
        )
    with pytest.raises((ValueError, FileNotFoundError)):
        LocalWikipediaSampleProvider(tmp_path).prepare(None)


def test_manifest_rejects_duplicate_articles(tmp_path: Path) -> None:
    write_sample(tmp_path)
    manifest = WikipediaSampleManifest.model_validate_json(
        (tmp_path / "manifest.json").read_bytes()
    )
    with pytest.raises(ValueError, match="duplicate canonical"):
        WikipediaSampleManifest(articles=manifest.articles * 2)


def test_downloader_keeps_prior_manifest_on_failed_expansion_and_resumes_cached_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.external_sources import fetch_wikipedia_sample as downloader

    write_sample(tmp_path)
    original = (tmp_path / "manifest.json").read_bytes()
    titles = tmp_path / "titles.txt"
    titles.write_text("First\nSecond\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fetch_wikipedia_sample",
            "--limit",
            "2",
            "--titles",
            str(titles),
            "--destination",
            str(tmp_path),
        ],
    )
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    fetched = []

    def response(request, timeout):
        title = "First" if "/First/" in request.full_url else "Second"
        fetched.append(title)
        if title == "Second" and fetched.count("Second") == 1:
            raise HTTPError(request.full_url, 404, "missing", {}, None)
        return BytesIO(
            json.dumps(
                {
                    "key": title,
                    "title": title,
                    "id": 1 if title == "First" else 2,
                    "latest": {"id": 10},
                    "license": {
                        "url": "https://creativecommons.org/licenses/by-sa/4.0/"
                    },
                    "html": f"<p>{title} is a fixture widget.</p>",
                }
            ).encode()
        )

    monkeypatch.setattr(downloader, "urlopen", response)
    with pytest.raises(HTTPError):
        downloader.main()
    assert (tmp_path / "manifest.json").read_bytes() == original
    downloader.main()
    assert fetched == ["First", "Second", "Second"]
    snapshot = LocalWikipediaSampleProvider(tmp_path).prepare(None)
    assert [item.title for item in snapshot.reader.article_descriptors()] == [
        "First",
        "Second",
    ]
