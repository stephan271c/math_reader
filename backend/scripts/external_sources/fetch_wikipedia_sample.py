"""Fetch up to 100 fixed Wikipedia articles, caching exact HTML without images.

Run from backend: uv run python -m
scripts.external_sources.fetch_wikipedia_sample --limit 10
Repeat with --limit 100 to grow the manifest using the same cached revisions.
"""

from __future__ import annotations

import argparse
import gzip
import json
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.wikipedia_sample import (
    MAX_ARTICLE_BYTES,
    MAX_SAMPLE_ARTICLES,
    LocalWikipediaSampleProvider,
    LocalWikipediaSampleReader,
    WikipediaSampleArticle,
    WikipediaSampleManifest,
)
from app.external_sources.wikipedia_sync import (
    canonical_wikipedia_url,
    wikipedia_article_to_document,
)

DEFAULT_TITLES = Path(__file__).with_name("wikipedia_sample_titles.txt")
DEFAULT_DESTINATION = (
    Path(__file__).resolve().parents[3] / ".runtime/external_sources/wikipedia-sample"
)


def _write_atomic(path: Path, contents: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100, choices=range(1, 101))
    parser.add_argument("--titles", type=Path, default=DEFAULT_TITLES)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    titles = [
        line.strip()
        for line in args.titles.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ][: args.limit]
    if len(titles) != args.limit or len(set(titles)) != len(titles):
        parser.error(
            "The title list must contain the requested number of unique titles"
        )
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    metadata_dir = destination / "articles"
    metadata_dir.mkdir(exist_ok=True)
    articles: list[WikipediaSampleArticle] = []
    for index, title in enumerate(titles, 1):
        cache_path = metadata_dir / f"{sha256(title.encode()).hexdigest()}.json"
        if cache_path.exists():
            item = WikipediaSampleArticle.model_validate_json(cache_path.read_bytes())
        else:
            url = (
                "https://en.wikipedia.org/w/rest.php/v1/page/"
                + quote(title, safe="")
                + "/with_html"
            )
            request = Request(
                url,
                headers={
                    "User-Agent": "MathReader/0.1 (bounded mathematics corpus evaluation)",
                    "Accept": "application/json",
                },
            )
            for attempt in range(4):
                try:
                    with urlopen(request, timeout=45) as response:
                        payload = response.read(2 * MAX_ARTICLE_BYTES + 1)
                    break
                except HTTPError as error:
                    if error.code not in (429, 503) or attempt == 3:
                        raise
                    retry_after = error.headers.get("Retry-After", "")
                    delay = (
                        int(retry_after)
                        if retry_after.isdecimal()
                        else 15 * (attempt + 1)
                    )
                    if delay > 60:
                        raise
                    print(
                        f"Wikipedia requested a pause; retrying {title} in {delay}s",
                        flush=True,
                    )
                    time.sleep(max(1, delay))
            if len(payload) > 2 * MAX_ARTICLE_BYTES:
                raise ValueError(f"Wikipedia response exceeds byte bound: {title}")
            data = json.loads(payload)
            html = data["html"].encode("utf-8")
            if not 0 < len(html) <= MAX_ARTICLE_BYTES:
                raise ValueError(f"Wikipedia article exceeds byte bound: {title}")
            item = WikipediaSampleArticle(
                path=data["key"],
                title=data["title"],
                page_id=data["id"],
                revision_id=data["latest"]["id"],
                html_sha256=sha256(html).hexdigest(),
                canonical_url=canonical_wikipedia_url(data["key"]),
                license_url=data["license"]["url"],
            )
            # Check conversion before admitting this article into the cache.
            wikipedia_article_to_document(item.path, item.title, html.decode("utf-8"))
            _write_atomic(
                destination / f"{item.html_sha256}.html.gz",
                gzip.compress(html, mtime=0),
            )
            _write_atomic(cache_path, item.model_dump_json(indent=2).encode())
            time.sleep(2)
        articles.append(item)
        print(
            f"{index}/{len(titles)} {item.title} (revision {item.revision_id})",
            flush=True,
        )

    manifest = WikipediaSampleManifest(articles=tuple(articles))
    assert len(manifest.articles) <= MAX_SAMPLE_ARTICLES
    reader = LocalWikipediaSampleReader(destination, manifest)
    rows = []
    for descriptor in reader.article_descriptors():
        article = reader.get_article(descriptor.path)
        document = wikipedia_article_to_document(
            article.path, article.title, article.html
        )
        chunks = build_external_source_chunks(document)
        rows.append(
            {
                "title": article.title,
                "html_bytes": len(article.html.encode()),
                "markdown_chars": len(document.markdown),
                "sections": len(document.sections),
                "chunks": len(chunks),
                "links": len(document.link_occurrences),
            }
        )
    # All cached content and conversions must pass before the new selection goes live.
    _write_atomic(
        destination / "manifest.json", manifest.model_dump_json(indent=2).encode()
    )
    snapshot = LocalWikipediaSampleProvider(destination).prepare(None)
    report: dict[str, object] = {"checkpoint": snapshot.checkpoint}
    report["articles"] = rows
    report["compressed_html_bytes"] = sum(
        (destination / f"{item.html_sha256}.html.gz").stat().st_size
        for item in articles
    )
    _write_atomic(destination / "report.json", json.dumps(report, indent=2).encode())
    print(
        f"Verified {len(rows)} articles, {sum(row['chunks'] for row in rows)} chunks; "
        f"{report['compressed_html_bytes']} compressed HTML bytes.\nSnapshot: {destination}"
    )


if __name__ == "__main__":
    main()
