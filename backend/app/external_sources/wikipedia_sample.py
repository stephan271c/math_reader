"""Verified, bounded local Wikipedia snapshots using the ordinary import contract."""

from __future__ import annotations

import gzip
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.external_sources.wikipedia import required_wikipedia_article_path
from app.external_sources.wikipedia_zim import (
    PreparedWikipediaSnapshot,
    WikipediaArticle,
    WikipediaArticleDescriptor,
)

MAX_SAMPLE_ARTICLES = 100
MAX_ARTICLE_BYTES = 4_000_000


class WikipediaSampleArticle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    title: str = Field(min_length=1)
    page_id: int = Field(gt=0)
    revision_id: int = Field(gt=0)
    html_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    canonical_url: str
    license_url: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return required_wikipedia_article_path(value)


class WikipediaSampleManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    articles: tuple[WikipediaSampleArticle, ...] = Field(
        min_length=1, max_length=MAX_SAMPLE_ARTICLES
    )

    @model_validator(mode="after")
    def require_unique_articles(self) -> WikipediaSampleManifest:
        if len({item.path for item in self.articles}) != len(self.articles) or len(
            {item.page_id for item in self.articles}
        ) != len(self.articles):
            raise ValueError("Wikipedia sample contains duplicate canonical articles")
        return self


class LocalWikipediaSampleReader:
    def __init__(self, directory: Path, manifest: WikipediaSampleManifest) -> None:
        self.directory = directory
        self.articles = {item.path: item for item in manifest.articles}

    def article_descriptors(self) -> tuple[WikipediaArticleDescriptor, ...]:
        return tuple(
            WikipediaArticleDescriptor(path=item.path, title=item.title)
            for item in self.articles.values()
        )

    def get_article(self, path: str) -> WikipediaArticle:
        item = self.articles[path]
        with gzip.open(self.directory / f"{item.html_sha256}.html.gz", "rb") as stream:
            html = stream.read(MAX_ARTICLE_BYTES + 1)
        if (
            len(html) > MAX_ARTICLE_BYTES
            or sha256(html).hexdigest() != item.html_sha256
        ):
            raise ValueError(f"Wikipedia sample content failed verification: {path}")
        return WikipediaArticle(
            path=item.path, title=item.title, html=html.decode("utf-8")
        )


class LocalWikipediaSampleProvider:
    """Never consult Kiwix or the network; publish exactly the local manifest."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory.resolve()

    def prepare(self, previous_checkpoint: str | None) -> PreparedWikipediaSnapshot:
        del previous_checkpoint
        with (self.directory / "manifest.json").open("rb") as stream:
            contents = stream.read(1_000_001)
        if len(contents) > 1_000_000:
            raise ValueError("Wikipedia sample manifest exceeds its byte bound")
        manifest = WikipediaSampleManifest.model_validate_json(contents)
        reader = LocalWikipediaSampleReader(self.directory, manifest)
        # Validate the entire snapshot before any publication or reconciliation.
        for item in manifest.articles:
            reader.get_article(item.path)
        return PreparedWikipediaSnapshot(
            checkpoint=sha256(b"wikipedia-sample-v1\0" + contents).hexdigest(),
            reader=reader,
            retained_archive_path=self.directory,
        )
