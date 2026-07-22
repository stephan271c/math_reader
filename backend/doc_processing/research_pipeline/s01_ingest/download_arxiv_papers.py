#!/usr/bin/env python3
"""Write canonical arXiv acquisition results into the historical corpus layout."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
import time

import requests

from doc_processing.arxiv import (
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivReference,
    ArxivSourceFetch,
    ArxivSourceStatus,
    ArxivTransportError,
    ResolvedArxivMetadata,
    normalize_arxiv_reference,
)
from doc_processing.arxiv.acquisition import (
    artifact_url,
    collect_bounded,
    parse_metadata,
    validate_artifact_url,
)
from doc_processing.arxiv.contracts import HttpResult
from doc_processing.arxiv.source_inspection import inspect_source_payload
from project_paths import DATA_ROOT


BUCKET_SIZE = 100
PROGRESS_FILE = "download_progress.json"
REQUEST_INTERVAL_SECONDS = 3.0
REQUEST_TIMEOUT_SECONDS = 60.0
METADATA_MAX_BYTES = 2 * 1024 * 1024
PDF_MAX_BYTES = 50 * 1024 * 1024
SOURCE_MAX_BYTES = 25 * 1024 * 1024
SOURCE_EXPANDED_MAX_BYTES = 100 * 1024 * 1024


class ResearchArxivClient:
    """Own the historical downloader's synchronous pacing and HTTP behavior."""

    def __init__(self, session: requests.Session) -> None:
        self.session = session
        self._last_started_at: float | None = None

    async def resolve_metadata(
        self, requested: ArxivReference
    ) -> ResolvedArxivMetadata:
        result = await self.request(
            requested,
            ArtifactKind.metadata,
            max_bytes=METADATA_MAX_BYTES,
        )
        if result.status_code != 200 or result.payload is None:
            raise ArxivTransportError(f"metadata_http_{result.status_code}")
        return parse_metadata(result.payload, requested=requested)

    async def fetch_source(self, exact: ArxivReference) -> ArxivSourceFetch:
        try:
            result = await self.request(
                exact,
                ArtifactKind.source,
                max_bytes=SOURCE_MAX_BYTES,
            )
        except ArxivDownloadLimitError:
            return ArxivSourceFetch.unavailable("source_download_too_large")
        if result.status_code in {403, 404}:
            return ArxivSourceFetch.unavailable(f"source_http_{result.status_code}")
        if result.status_code != 200 or result.payload is None:
            return ArxivSourceFetch.transient(f"source_http_{result.status_code}")
        try:
            inspection = inspect_source_payload(
                result.payload,
                max_expanded_bytes=SOURCE_EXPANDED_MAX_BYTES,
            )
        except ValueError:
            return ArxivSourceFetch.unavailable("source_archive_invalid_or_oversized")
        if not inspection.contains_tex:
            return ArxivSourceFetch.unavailable("source_contains_no_tex")
        return ArxivSourceFetch.downloaded(
            result.payload,
            magic_type=inspection.magic_type,
        )

    async def request(
        self,
        reference: ArxivReference,
        kind: ArtifactKind,
        *,
        max_bytes: int,
    ) -> HttpResult:
        url = validate_artifact_url(
            artifact_url(reference, kind),
            reference=reference,
            kind=kind,
        )
        return await asyncio.to_thread(self._request, url, max_bytes)

    def _request(self, url: str, max_bytes: int) -> HttpResult:
        now = time.monotonic()
        if self._last_started_at is not None:
            remaining = REQUEST_INTERVAL_SECONDS - (now - self._last_started_at)
            if remaining > 0:
                time.sleep(remaining)
        self._last_started_at = time.monotonic()
        with self.session.get(
            url,
            timeout=REQUEST_TIMEOUT_SECONDS,
            stream=True,
            allow_redirects=False,
        ) as response:
            headers = {name.lower(): value for name, value in response.headers.items()}
            if response.status_code != 200:
                return HttpResult(response.status_code, None, headers)
            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        raise ArxivDownloadLimitError()
                except ValueError:
                    pass
            payload = collect_bounded(
                response.iter_content(chunk_size=64 * 1024),
                max_bytes=max_bytes,
            )
            return HttpResult(200, payload, headers)


def load_papers_from_csv(csv_path: str) -> list[dict]:
    with open(csv_path, encoding="utf-8") as handle:
        return [
            {
                "id": row["id"],
                "title": row.get("title", ""),
                "doi": row.get("doi", ""),
                "license": row.get("license", ""),
                "original_index": index,
            }
            for index, row in enumerate(csv.DictReader(handle), start=1)
        ]


def load_progress(progress_path: str) -> dict:
    path = Path(progress_path)
    if not path.exists():
        return {"completed": [], "failed": [], "skipped": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("skipped", [])
    return data


def save_progress(progress_path: str, progress: dict) -> None:
    Path(progress_path).write_text(json.dumps(progress, indent=2), encoding="utf-8")


def get_bucket_name(paper_index: int) -> str:
    bucket_start = ((paper_index - 1) // BUCKET_SIZE) * BUCKET_SIZE + 1
    return f"{bucket_start}-{bucket_start + BUCKET_SIZE - 1}"


async def download_paper(
    paper_id: str,
    paper_index: int,
    data_dir: str,
    client: ResearchArxivClient,
    *,
    src_only: bool = False,
) -> tuple[bool, dict, bool]:
    """Adapt canonical exact acquisition to historical PDF/source filenames."""

    paper_dir = (
        Path(data_dir) / get_bucket_name(paper_index) / paper_id.replace("/", "_")
    )
    paper_dir.mkdir(parents=True, exist_ok=True)
    stem = paper_id.replace("/", "_")
    pdf_path = paper_dir / f"{stem}.pdf"
    source_path = paper_dir / f"{stem}_source.tar.gz"
    result = {
        "id": paper_id,
        "pdf": {"success": src_only or pdf_path.exists(), "message": "Already exists"},
        "src": {"success": source_path.exists(), "message": "Already exists"},
    }
    if (src_only or pdf_path.exists()) and source_path.exists():
        return True, result, False

    try:
        requested = normalize_arxiv_reference(paper_id)
        metadata = await client.resolve_metadata(requested)
        exact = metadata.reference
        if not src_only and not pdf_path.exists():
            pdf = await client.request(exact, ArtifactKind.pdf, max_bytes=PDF_MAX_BYTES)
            if pdf.status_code != 200 or pdf.payload is None:
                result["pdf"] = {"success": False, "message": f"HTTP {pdf.status_code}"}
            else:
                pdf_path.write_bytes(pdf.payload)
                result["pdf"] = {"success": True, "message": "Success"}
        if not source_path.exists():
            source = await client.fetch_source(exact)
            if source.status is ArxivSourceStatus.downloaded:
                assert source.payload is not None
                source_path.write_bytes(source.payload)
                result["src"] = {"success": True, "message": "Success"}
            else:
                result["src"] = {
                    "success": False,
                    "message": source.diagnostic,
                }
    except Exception as exc:
        message = f"{type(exc).__name__}"
        if not result["pdf"]["success"]:
            result["pdf"]["message"] = message
        if not result["src"]["success"]:
            result["src"]["message"] = message

    success = bool(result["pdf"]["success"] and result["src"]["success"])
    permanent = not success and all(
        "404" in str(result[kind]["message"])
        for kind in (("src",) if src_only else ("pdf", "src"))
    )
    return success, result, permanent


async def _run(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    progress_path = data_dir / PROGRESS_FILE
    papers = load_papers_from_csv(args.csv_file)
    progress = load_progress(str(progress_path))
    completed = set(progress["completed"])
    skipped = set(progress["skipped"])
    pending = [p for p in papers if p["id"] not in completed | skipped]
    if args.limit is not None:
        pending = pending[: args.limit]

    with requests.Session() as session:
        session.headers.update(
            {
                "User-Agent": "MathReader research acquisition",
                "Accept-Encoding": "identity",
            }
        )
        client = ResearchArxivClient(session)
        try:
            for index, paper in enumerate(pending, start=1):
                success, result, permanent = await download_paper(
                    paper["id"],
                    paper["original_index"],
                    str(data_dir),
                    client,
                    src_only=args.src_only,
                )
                paper_id = paper["id"]
                if paper_id in progress["failed"]:
                    progress["failed"].remove(paper_id)
                target = (
                    "completed" if success else "skipped" if permanent else "failed"
                )
                if paper_id not in progress[target]:
                    progress[target].append(paper_id)
                print(f"[{index}/{len(pending)}] {paper_id}: {result}")
                if index % 10 == 0:
                    save_progress(str(progress_path), progress)
        finally:
            save_progress(str(progress_path), progress)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download exact arXiv PDF/source pairs"
    )
    parser.add_argument("csv_file")
    parser.add_argument("--data-dir", default=str(DATA_ROOT))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--src-only", action="store_true")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
