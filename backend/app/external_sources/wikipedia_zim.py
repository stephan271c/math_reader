"""Worker-only acquisition and enumeration of verified Wikipedia ZIM snapshots."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
from threading import RLock
from typing import Any, BinaryIO, Callable, Protocol
from uuid import uuid4

from app.core.config import Settings
from app.external_sources.wikipedia import required_wikipedia_article_path
from app.external_sources.wikipedia_update import (
    discover_latest_wikipedia_metalink,
    load_wikipedia_archive_manifest,
    update_wikipedia_archive,
)


class WikipediaZimImportError(RuntimeError):
    """A verified worker snapshot could not be enumerated safely."""


class WikipediaArticleAdmissionError(WikipediaZimImportError):
    """An enumerated ZIM entry is not an admitted HTML article."""


def _no_snapshot_action() -> None:
    return None


@dataclass(frozen=True, slots=True)
class WikipediaArticleDescriptor:
    path: str
    title: str


@dataclass(frozen=True, slots=True)
class WikipediaArticle:
    path: str
    title: str
    html: str


class WikipediaArchiveReader(Protocol):
    def article_descriptors(self) -> tuple[WikipediaArticleDescriptor, ...]: ...

    def get_article(self, path: str) -> WikipediaArticle: ...


@dataclass(frozen=True, slots=True)
class PreparedWikipediaSnapshot:
    checkpoint: str
    reader: WikipediaArchiveReader
    retained_archive_path: Path
    promote: Callable[[], None] = _no_snapshot_action
    cleanup: Callable[[], None] = _no_snapshot_action


class WikipediaSnapshotProvider(Protocol):
    def prepare(self, previous_checkpoint: str | None) -> PreparedWikipediaSnapshot: ...


class LibzimWikipediaArchive:
    """Narrow libzim reader used only by the external-source worker."""

    def __init__(self, path: Path, *, max_article_bytes: int = 4_000_000) -> None:
        if max_article_bytes < 1:
            raise ValueError("Wikipedia article byte bound must be positive.")
        archive_path = path.resolve()
        if not archive_path.is_file():
            raise WikipediaZimImportError(
                f"Wikipedia ZIM does not exist: {archive_path}"
            )
        try:
            reader_module = importlib.import_module("libzim.reader")
            archive = reader_module.Archive(archive_path)
        except (ImportError, RuntimeError) as exc:
            raise WikipediaZimImportError(
                "The external-source worker requires python-libzim to import Wikipedia."
            ) from exc
        try:
            valid = archive.check()
        except Exception as exc:
            raise WikipediaZimImportError("Wikipedia ZIM validation failed.") from exc
        if not valid:
            raise WikipediaZimImportError("Wikipedia ZIM checksum is invalid.")
        self.path = archive_path
        self._archive = archive
        self._uses_legacy_namespaces = not archive.has_new_namespace_scheme
        self._max_article_bytes = max_article_bytes
        self._lock = RLock()

    def article_descriptors(self) -> tuple[WikipediaArticleDescriptor, ...]:
        descriptors: list[WikipediaArticleDescriptor] = []
        seen: set[str] = set()
        with self._lock:
            for entry_id in range(self._archive.entry_count):
                try:
                    entry = self._archive._get_entry_by_id(entry_id)
                except (KeyError, RuntimeError) as exc:
                    raise WikipediaZimImportError(
                        f"Wikipedia ZIM enumeration failed at entry {entry_id}."
                    ) from exc
                if entry.is_redirect:
                    continue
                try:
                    path = _required_article_path(
                        entry.path,
                        uses_legacy_namespaces=self._uses_legacy_namespaces,
                    )
                    title = _required_title(entry.title)
                except WikipediaArticleAdmissionError:
                    continue
                try:
                    item = entry.get_item()
                except (KeyError, RuntimeError) as exc:
                    raise WikipediaZimImportError(
                        f"Wikipedia ZIM entry metadata is unavailable: {path}"
                    ) from exc
                if item.mimetype != "text/html" or item.size > self._max_article_bytes:
                    continue
                if path in seen:
                    continue
                seen.add(path)
                descriptors.append(WikipediaArticleDescriptor(path=path, title=title))
        return tuple(sorted(descriptors, key=lambda item: item.path))

    def get_article(self, path: str) -> WikipediaArticle:
        admitted_path = _required_article_path(path)
        lookup_path = (
            f"A/{admitted_path}" if self._uses_legacy_namespaces else admitted_path
        )
        with self._lock:
            try:
                entry = self._archive.get_entry_by_path(lookup_path)
                if entry.is_redirect:
                    raise WikipediaArticleAdmissionError(
                        f"Wikipedia entry is a redirect: {admitted_path}"
                    )
                item = entry.get_item()
            except WikipediaArticleAdmissionError:
                raise
            except (KeyError, RuntimeError) as exc:
                raise WikipediaZimImportError(
                    f"Wikipedia article is unavailable: {admitted_path}"
                ) from exc
            if item.mimetype != "text/html":
                raise WikipediaArticleAdmissionError(
                    f"Wikipedia entry is not HTML: {admitted_path}"
                )
            if item.size > self._max_article_bytes:
                raise WikipediaArticleAdmissionError(
                    f"Wikipedia article exceeds the admitted byte bound: {admitted_path}"
                )
            try:
                html = bytes(item.content).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise WikipediaArticleAdmissionError(
                    f"Wikipedia article is not UTF-8: {admitted_path}"
                ) from exc
            return WikipediaArticle(
                path=_required_article_path(
                    entry.path,
                    uses_legacy_namespaces=self._uses_legacy_namespaces,
                ),
                title=_required_title(entry.title),
                html=html,
            )


StreamOpener = Callable[[str], BinaryIO]


class KiwixWikipediaSnapshotProvider:
    """Keep exactly one verified archive as a bounded worker-side cache."""

    def __init__(
        self,
        settings: Settings,
        *,
        opener: StreamOpener | None = None,
        reader_factory: Callable[[Path], WikipediaArchiveReader] | None = None,
    ) -> None:
        archive_path = settings.external_source_wikipedia_zim_path
        if archive_path is None:
            raise WikipediaZimImportError(
                "Wikipedia background import requires a worker archive path."
            )
        self.settings = settings
        self.archive_path = archive_path
        self.opener = opener
        self.reader_factory = reader_factory or LibzimWikipediaArchive

    def prepare(self, previous_checkpoint: str | None) -> PreparedWikipediaSnapshot:
        metalink_url = discover_latest_wikipedia_metalink(
            self.settings.external_source_wikipedia_index_url,
            opener=self.opener,
        )
        manifest = load_wikipedia_archive_manifest(
            metalink_url,
            opener=self.opener,
        )
        if previous_checkpoint == manifest.sha256 and self.archive_path.is_file():
            try:
                cached_reader = self.reader_factory(self.archive_path)
            except Exception:
                pass
            else:
                return PreparedWikipediaSnapshot(
                    checkpoint=manifest.sha256,
                    reader=cached_reader,
                    retained_archive_path=self.archive_path.resolve(),
                )

        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_prefix = f".{self.archive_path.name}.candidate."
        for pattern in (
            f"{candidate_prefix}*.zim",
            f".{candidate_prefix}*.zim.*.partial",
        ):
            for stale_candidate in self.archive_path.parent.glob(pattern):
                stale_candidate.unlink(missing_ok=True)
        candidate = self.archive_path.with_name(f"{candidate_prefix}{uuid4().hex}.zim")
        try:

            def validate_archive(path: Path) -> None:
                self.reader_factory(path)

            update_wikipedia_archive(
                metalink_url=metalink_url,
                destination=candidate,
                opener=self.opener,
                validate_archive=validate_archive,
                manifest=manifest,
            )
            reader = self.reader_factory(candidate)

            def promote() -> None:
                os.replace(candidate, self.archive_path)
                _fsync_directory(self.archive_path.parent)

            return PreparedWikipediaSnapshot(
                checkpoint=manifest.sha256,
                reader=reader,
                retained_archive_path=candidate.resolve(),
                promote=promote,
                cleanup=lambda: candidate.unlink(missing_ok=True),
            )
        except BaseException:
            candidate.unlink(missing_ok=True)
            raise


def _required_article_path(
    value: object,
    *,
    uses_legacy_namespaces: bool = False,
) -> str:
    if uses_legacy_namespaces and isinstance(value, str) and value.startswith("A/"):
        value = value[2:]
    try:
        return required_wikipedia_article_path(value)
    except ValueError as exc:
        raise WikipediaArticleAdmissionError(
            "Wikipedia article path is invalid."
        ) from exc


def _required_title(value: Any) -> str:
    normalized = " ".join(str(value or "").split())
    if not normalized:
        raise WikipediaArticleAdmissionError("Wikipedia article title is missing.")
    return normalized


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "KiwixWikipediaSnapshotProvider",
    "LibzimWikipediaArchive",
    "PreparedWikipediaSnapshot",
    "WikipediaArchiveReader",
    "WikipediaArticle",
    "WikipediaArticleDescriptor",
    "WikipediaArticleAdmissionError",
    "WikipediaSnapshotProvider",
    "WikipediaZimImportError",
]
