#!/usr/bin/env python3
"""Write canonical arXiv acquisition results into the historical corpus layout."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path

import requests

from doc_processing.arxiv import (
    AcquisitionPolicy,
    ArtifactKind,
    ArxivAcquisitionClient,
    ArxivRequestGate,
    ArxivSourceStatus,
    normalize_arxiv_reference,
)
from doc_processing.arxiv.requests_transport import RequestsArxivTransport
from project_paths import DATA_ROOT


BUCKET_SIZE = 100
PROGRESS_FILE = "download_progress.json"
REQUEST_INTERVAL_SECONDS = 3.0
REQUEST_TIMEOUT_SECONDS = 60.0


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
    client: ArxivAcquisitionClient,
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
            pdf = await client.request(
                exact, ArtifactKind.pdf, max_bytes=client.policy.pdf_max_bytes
            )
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
        client = ArxivAcquisitionClient(
            RequestsArxivTransport(session, timeout_seconds=REQUEST_TIMEOUT_SECONDS),
            AcquisitionPolicy(),
            gate=ArxivRequestGate(REQUEST_INTERVAL_SECONDS),
        )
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
