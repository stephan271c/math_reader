"""Verified, staged replacement of the local mathematics Wikipedia ZIM."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import hmac
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Callable, Final
from urllib.parse import urlparse
from urllib.parse import urljoin
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from app.external_sources.workspace import check_workspace_cancellation

_ARCHIVE_NAME_RE: Final = re.compile(
    r"^wikipedia_en_mathematics_nopic_\d{4}-\d{2}\.zim$"
)
_METALINK_NAMESPACE: Final = "{urn:ietf:params:xml:ns:metalink}"
_ARCHIVE_INDEX_ENTRY_RE: Final = re.compile(
    r'href=["\'](?P<name>wikipedia_en_mathematics_nopic_\d{4}-\d{2}\.zim)["\']'
)


class WikipediaArchiveUpdateError(RuntimeError):
    """A remote archive could not be safely published."""


@dataclass(frozen=True, slots=True)
class WikipediaArchiveManifest:
    filename: str
    size: int
    sha256: str
    urls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WikipediaArchiveUpdateResult:
    path: Path
    filename: str
    size: int
    sha256: str
    source_url: str


StreamOpener = Callable[[str], BinaryIO]
ArchiveValidator = Callable[[Path], None]


def parse_wikipedia_metalink(
    payload: bytes,
    *,
    max_manifest_bytes: int = 1_000_000,
    max_archive_bytes: int = 2_000_000_000,
) -> WikipediaArchiveManifest:
    """Admit one Kiwix Metalink without trusting its filename or mirrors."""

    if not payload or len(payload) > max_manifest_bytes:
        raise WikipediaArchiveUpdateError("Wikipedia Metalink is empty or too large.")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise WikipediaArchiveUpdateError(
            "Wikipedia Metalink XML is malformed."
        ) from exc
    files = root.findall(f"{_METALINK_NAMESPACE}file")
    if len(files) != 1:
        raise WikipediaArchiveUpdateError(
            "Wikipedia Metalink must describe one archive."
        )
    filename = files[0].get("name") or ""
    if not _ARCHIVE_NAME_RE.fullmatch(filename):
        raise WikipediaArchiveUpdateError("Wikipedia Metalink filename is unexpected.")
    size_text = files[0].findtext(f"{_METALINK_NAMESPACE}size")
    try:
        size = int(size_text or "")
    except ValueError as exc:
        raise WikipediaArchiveUpdateError(
            "Wikipedia Metalink size is invalid."
        ) from exc
    if size < 1 or size > max_archive_bytes:
        raise WikipediaArchiveUpdateError(
            "Wikipedia archive size is outside configured bounds."
        )
    hashes = {
        (node.get("type") or "").casefold(): (node.text or "").strip().casefold()
        for node in files[0].findall(f"{_METALINK_NAMESPACE}hash")
    }
    sha256 = hashes.get("sha-256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise WikipediaArchiveUpdateError("Wikipedia Metalink lacks a valid SHA-256.")
    urls = tuple(
        text
        for node in files[0].findall(f"{_METALINK_NAMESPACE}url")
        if (text := (node.text or "").strip()) and _admitted_archive_url(text, filename)
    )
    if not urls:
        raise WikipediaArchiveUpdateError(
            "Wikipedia Metalink has no admitted HTTPS mirror."
        )
    return WikipediaArchiveManifest(
        filename=filename,
        size=size,
        sha256=sha256,
        urls=urls,
    )


def update_wikipedia_archive(
    *,
    metalink_url: str,
    destination: Path,
    opener: StreamOpener | None = None,
    validate_archive: ArchiveValidator | None = None,
    max_manifest_bytes: int = 1_000_000,
    max_archive_bytes: int = 2_000_000_000,
    chunk_bytes: int = 1024 * 1024,
    manifest: WikipediaArchiveManifest | None = None,
) -> WikipediaArchiveUpdateResult:
    """Download, verify, validate, then atomically replace ``destination``.

    The temporary file lives beside the destination so ``os.replace`` remains
    an atomic same-filesystem publication. Any failure removes only staging and
    leaves the previously configured archive intact.
    """

    if chunk_bytes < 1:
        raise ValueError("Wikipedia download chunk size must be positive.")
    check_workspace_cancellation()
    if urlparse(metalink_url).scheme != "https":
        raise WikipediaArchiveUpdateError("Wikipedia Metalink URL must use HTTPS.")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    stream_opener = opener or _urlopen_stream
    manifest = manifest or load_wikipedia_archive_manifest(
        metalink_url,
        opener=stream_opener,
        max_manifest_bytes=max_manifest_bytes,
        max_archive_bytes=max_archive_bytes,
    )
    source_url = manifest.urls[0]
    validator = validate_archive or _validate_with_optional_libzim
    staging: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".partial",
            dir=destination.parent,
            delete=False,
        ) as output:
            staging = Path(output.name)
            digest = hashlib.sha256()
            total = 0
            try:
                source = stream_opener(source_url)
            except Exception as exc:
                raise WikipediaArchiveUpdateError(
                    f"Could not download Wikipedia archive from {source_url}."
                ) from exc
            with closing(source):
                read_chunk = getattr(source, "read1", source.read)
                while True:
                    check_workspace_cancellation()
                    # HTTPResponse.read(n) can wait for many small receives;
                    # read1 returns after at most one socket read (60s timeout).
                    block = read_chunk(chunk_bytes)
                    check_workspace_cancellation()
                    if not block:
                        break
                    total += len(block)
                    if total > manifest.size or total > max_archive_bytes:
                        raise WikipediaArchiveUpdateError(
                            "Wikipedia archive exceeds its admitted size."
                        )
                    digest.update(block)
                    output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if total != manifest.size:
            raise WikipediaArchiveUpdateError(
                f"Wikipedia archive size mismatch: expected {manifest.size}, got {total}."
            )
        actual_sha256 = digest.hexdigest()
        if not hmac.compare_digest(actual_sha256, manifest.sha256):
            raise WikipediaArchiveUpdateError("Wikipedia archive SHA-256 mismatch.")
        check_workspace_cancellation()
        validator(staging)
        check_workspace_cancellation()
        os.replace(staging, destination)
        staging = None
        _fsync_directory(destination.parent)
        return WikipediaArchiveUpdateResult(
            path=destination,
            filename=manifest.filename,
            size=manifest.size,
            sha256=manifest.sha256,
            source_url=source_url,
        )
    except WikipediaArchiveUpdateError:
        raise
    except Exception as exc:
        raise WikipediaArchiveUpdateError(
            f"Wikipedia archive validation failed: {exc}"
        ) from exc
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def discover_latest_wikipedia_metalink(
    index_url: str,
    *,
    opener: StreamOpener | None = None,
    max_index_bytes: int = 5_000_000,
) -> str:
    """Resolve the newest dated mathematics nopic Metalink from Kiwix's index."""

    parsed = urlparse(index_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise WikipediaArchiveUpdateError("Wikipedia archive index must use HTTPS.")
    payload = _read_bounded(
        opener or _urlopen_stream,
        index_url,
        max_bytes=max_index_bytes,
        description="Wikipedia archive index",
    )
    try:
        listing = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WikipediaArchiveUpdateError(
            "Wikipedia archive index is not UTF-8."
        ) from exc
    names = sorted(set(_ARCHIVE_INDEX_ENTRY_RE.findall(listing)))
    if not names:
        raise WikipediaArchiveUpdateError(
            "Wikipedia archive index has no admitted mathematics snapshot."
        )
    return urljoin(index_url.rstrip("/") + "/", f"{names[-1]}.meta4")


def load_wikipedia_archive_manifest(
    metalink_url: str,
    *,
    opener: StreamOpener | None = None,
    max_manifest_bytes: int = 1_000_000,
    max_archive_bytes: int = 2_000_000_000,
) -> WikipediaArchiveManifest:
    if urlparse(metalink_url).scheme != "https":
        raise WikipediaArchiveUpdateError("Wikipedia Metalink URL must use HTTPS.")
    payload = _read_bounded(
        opener or _urlopen_stream,
        metalink_url,
        max_bytes=max_manifest_bytes,
        description="Wikipedia Metalink",
    )
    return parse_wikipedia_metalink(
        payload,
        max_manifest_bytes=max_manifest_bytes,
        max_archive_bytes=max_archive_bytes,
    )


def _read_bounded(
    opener: StreamOpener,
    url: str,
    *,
    max_bytes: int,
    description: str,
) -> bytes:
    check_workspace_cancellation()
    try:
        stream = opener(url)
    except Exception as exc:
        raise WikipediaArchiveUpdateError(f"Could not download {description}.") from exc
    with closing(stream):
        read_chunk = getattr(stream, "read1", stream.read)
        chunks: list[bytes] = []
        total = 0
        while total <= max_bytes:
            check_workspace_cancellation()
            chunk = read_chunk(min(64 * 1024, max_bytes + 1 - total))
            check_workspace_cancellation()
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        payload = b"".join(chunks)
    if len(payload) > max_bytes:
        raise WikipediaArchiveUpdateError(f"{description} exceeds its byte bound.")
    return payload


def _admitted_archive_url(value: str, filename: str) -> bool:
    parsed = urlparse(value)
    return (
        parsed.scheme == "https"
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and Path(parsed.path).name == filename
        and not parsed.query
        and not parsed.fragment
    )


def _urlopen_stream(url: str) -> BinaryIO:
    # A finite timeout covers connection setup and each blocking socket read.
    return urlopen(url, timeout=60)  # type: ignore[return-value]


def _validate_with_optional_libzim(path: Path) -> None:
    from app.external_sources.wikipedia_zim import LibzimWikipediaArchive

    LibzimWikipediaArchive(path)


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
