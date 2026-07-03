#!/usr/bin/env python3
"""Download original arXiv PDFs and source bundles for an ingest manifest.

The input CSV row order is provenance: its 1-indexed positions determine stable
bucket paths for downloaded artifacts. Files are written as bytes returned by
arXiv without decompression or normalization so later stages can reason about
the original source artifacts.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import requests

from project_paths import DATA_ROOT

PDF_URL_TEMPLATE = "https://export.arxiv.org/pdf/{paper_id}"
SRC_URL_TEMPLATE = "https://export.arxiv.org/src/{paper_id}"

# Keep requests conservative for the export server while still allowing
# resumable bulk ingest.
BURST_SIZE = 4  # Number of requests per burst
BURST_SLEEP = 1.0  # Seconds to sleep between bursts
REQUEST_TIMEOUT = 60  # Timeout for each request in seconds

BUCKET_SIZE = 100  # Number of papers per bucket folder

PROGRESS_FILE = "download_progress.json"


def load_papers_from_csv(csv_path: str) -> list[dict]:
    """Load manifest rows while preserving their 1-indexed provenance position."""
    papers = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            papers.append(
                {
                    "id": row["id"],
                    "title": row.get("title", ""),
                    "doi": row.get("doi", ""),
                    "license": row.get("license", ""),
                    "original_index": idx,  # 1-indexed position in CSV
                }
            )
    return papers


def load_progress(progress_path: str) -> dict:
    """Load resumable download state stored beside the artifact tree."""
    if os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Older progress files predate permanent-skip tracking.
            if "skipped" not in data:
                data["skipped"] = []
            return data
    return {"completed": [], "failed": [], "skipped": []}


def save_progress(progress_path: str, progress: dict):
    """Persist resumable ingest state after each batch of source artifacts."""
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


def download_file(
    url: str, output_path: str, session: requests.Session
) -> tuple[bool, str, bool]:
    """Download one original arXiv artifact without transforming response bytes.

    Returns ``(success, message, permanent)``; ``permanent`` is reserved for
    unavailable artifacts such as 404s that should not be retried indefinitely.
    """
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT, stream=True)

        if response.status_code == 200:
            content_type = response.headers.get("Content-Type", "")

            # arXiv can return an HTML withdrawal/error page at a successful
            # endpoint; treating that as an artifact would break raw-byte
            # provenance for downstream processing.
            if "text/html" in content_type.lower():
                return (
                    False,
                    "Paper may be withdrawn or unavailable (received HTML instead of file)",
                    True,
                )

            with open(output_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True, "Success", False
        elif response.status_code == 404:
            return (
                False,
                "Not found (404)",
                True,
            )
        else:
            return False, f"HTTP {response.status_code}", False
    except requests.exceptions.Timeout:
        return False, "Request timed out", False
    except requests.exceptions.RequestException as e:
        return False, f"Request error: {str(e)}", False


def get_bucket_name(paper_index: int) -> str:
    """Return the stable bucket folder for a manifest row position.

    Examples:
        paper_index=1   -> "1-100"
        paper_index=100 -> "1-100"
        paper_index=101 -> "101-200"
        paper_index=250 -> "201-300"
    """
    bucket_start = ((paper_index - 1) // BUCKET_SIZE) * BUCKET_SIZE + 1
    bucket_end = bucket_start + BUCKET_SIZE - 1
    return f"{bucket_start}-{bucket_end}"


def download_paper(
    paper_id: str,
    paper_index: int,
    data_dir: str,
    session: requests.Session,
    src_only: bool = False,
) -> tuple[bool, dict, bool, int]:
    """Download the raw PDF/source artifact pair for one manifest row.

    The source endpoint may return tar, gzip, or plain TeX bytes. The file keeps
    the historical ``_source.tar.gz`` suffix as a storage convention only; this
    stage intentionally does not inspect or rewrite the payload.

    Args:
        paper_id: The arXiv paper ID
        paper_index: The 1-indexed position of this paper in the overall list
        data_dir: Base directory for storing papers
        session: Requests session for connection pooling
        src_only: If True, skip all PDF download checks and only process source files

    Returns:
        Tuple of:
        - success: bool
        - result: dict with details
        - is_permanent_failure: bool
        - requests_made: int (number of actual HTTP requests attempted)
        is_permanent_failure is True if the paper is retracted/unavailable:
        - in default mode: 404/permanent failure on BOTH PDF and source
        - in --src-only mode: 404/permanent failure on source
    """
    bucket_name = get_bucket_name(paper_index)
    paper_dir = Path(data_dir) / bucket_name / paper_id.replace("/", "_")
    paper_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "id": paper_id,
        "pdf": {"success": False, "message": "", "permanent": False},
        "src": {"success": False, "message": "", "permanent": False},
    }
    requests_made = 0

    if src_only:
        result["pdf"] = {
            "success": True,
            "message": "Skipped (--src-only)",
            "permanent": False,
        }
    else:
        pdf_url = PDF_URL_TEMPLATE.format(paper_id=paper_id)
        pdf_path = paper_dir / f"{paper_id.replace('/', '_')}.pdf"

        if pdf_path.exists():
            result["pdf"] = {
                "success": True,
                "message": "Already exists",
                "permanent": False,
            }
        else:
            requests_made += 1
            success, message, is_permanent = download_file(
                pdf_url, str(pdf_path), session
            )
            result["pdf"] = {
                "success": success,
                "message": message,
                "permanent": is_permanent,
            }
            if not success and pdf_path.exists():
                # Avoid leaving corrupt bytes at a provenance path that later
                # stages treat as an original arXiv artifact.
                pdf_path.unlink()

    src_url = SRC_URL_TEMPLATE.format(paper_id=paper_id)
    src_path = paper_dir / f"{paper_id.replace('/', '_')}_source.tar.gz"

    if src_path.exists():
        result["src"] = {
            "success": True,
            "message": "Already exists",
            "permanent": False,
        }
    else:
        requests_made += 1
        success, message, is_permanent = download_file(src_url, str(src_path), session)
        result["src"] = {
            "success": success,
            "message": message,
            "permanent": is_permanent,
        }
        if not success and src_path.exists():
            # The extension is only conventional, so existence alone cannot
            # distinguish a valid arXiv payload from an interrupted write.
            src_path.unlink()

    # Source-only mode supports backfilling source bundles for papers whose PDFs
    # were already handled elsewhere; otherwise this stage requires both raw
    # artifacts before marking the paper complete.
    if src_only:
        overall_success = result["src"]["success"]
        is_permanent_failure = (
            not result["src"]["success"] and result["src"]["permanent"]
        )
    else:
        overall_success = result["pdf"]["success"] and result["src"]["success"]
        # A single permanent miss can be endpoint-specific; only skip the whole
        # paper when both original artifact endpoints are permanently missing.
        is_permanent_failure = (
            not result["pdf"]["success"]
            and result["pdf"]["permanent"]
            and not result["src"]["success"]
            and result["src"]["permanent"]
        )

    return overall_success, result, is_permanent_failure, requests_made


def main():
    parser = argparse.ArgumentParser(
        description="Download arXiv papers (PDF and source) from a CSV file."
    )
    parser.add_argument(
        "csv_file", help="Path to CSV file containing paper IDs (must have 'id' column)"
    )
    parser.add_argument(
        "--data-dir",
        default=str(DATA_ROOT),
        help="Directory to store downloaded papers (default: data)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of papers to download (useful for testing)",
    )
    parser.add_argument(
        "--src-only",
        action="store_true",
        help="Only download/check source files; skip PDFs entirely",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    data_dir = Path(args.data_dir)
    progress_path = data_dir / PROGRESS_FILE

    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading papers from {csv_path}...")
    papers = load_papers_from_csv(str(csv_path))
    print(f"Found {len(papers)} papers in CSV")
    if args.src_only:
        print("Mode: source-only (PDF downloads disabled)")

    progress = load_progress(str(progress_path))
    completed_ids = set(progress["completed"])
    skipped_ids = set(progress["skipped"])

    print(f"Previously completed: {len(completed_ids)}")
    print(f"Previously skipped (unavailable/retracted): {len(skipped_ids)}")
    print(f"Previously failed (will retry): {len(progress['failed'])}")

    # Failed entries remain eligible because transient network and server errors
    # are common during bulk arXiv ingest.
    papers_to_download = []
    for paper in papers:
        paper_id = paper["id"]
        if paper_id not in completed_ids and paper_id not in skipped_ids:
            papers_to_download.append(paper)

    if args.limit:
        papers_to_download = papers_to_download[: args.limit]

    print(f"Papers to download: {len(papers_to_download)}")

    if not papers_to_download:
        print("No papers to download. All papers have been successfully downloaded.")
        return

    session = requests.Session()
    session.headers.update(
        {"User-Agent": "ArXiv Research Paper Downloader (https://arxiv.org/)"}
    )

    request_count = 0
    successful = 0
    failed = 0

    try:
        for i, paper in enumerate(papers_to_download):
            paper_id = paper["id"]
            paper_index = paper["original_index"]
            bucket_name = get_bucket_name(paper_index)
            print(
                f"\n[{i + 1}/{len(papers_to_download)}] Downloading {paper_id} -> {bucket_name}/..."
            )

            success, result, is_permanent_failure, requests_made = download_paper(
                paper_id,
                paper_index,
                str(data_dir),
                session,
                src_only=args.src_only,
            )

            request_count += requests_made

            if paper_id in progress["failed"]:
                progress["failed"].remove(paper_id)

            if success:
                progress["completed"].append(paper_id)
                successful += 1
            elif is_permanent_failure:
                progress["skipped"].append(paper_id)
                failed += 1
            else:
                progress["failed"].append(paper_id)
                failed += 1

            if args.src_only:
                pdf_status = f"- ({result['pdf']['message']})"
            else:
                pdf_status = (
                    "✓"
                    if result["pdf"]["success"]
                    else f"✗ ({result['pdf']['message']})"
                )
            src_status = (
                "✓" if result["src"]["success"] else f"✗ ({result['src']['message']})"
            )
            print(f"  PDF: {pdf_status}")
            print(f"  Source: {src_status}")
            if is_permanent_failure:
                print("  → Paper marked as skipped (will not retry)")

            # Progress is intentionally saved before process exit so a stopped
            # run does not lose many successful raw artifact downloads.
            if (i + 1) % 10 == 0:
                save_progress(str(progress_path), progress)

            while request_count >= BURST_SIZE:
                print(
                    f"  [Rate limit: sleeping {BURST_SLEEP}s after {BURST_SIZE} requests...]"
                )
                time.sleep(BURST_SLEEP)
                request_count -= BURST_SIZE

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Saving progress...")
    finally:
        save_progress(str(progress_path), progress)
        print("\n--- Summary ---")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total completed: {len(progress['completed'])}")
        print(f"Total skipped (unavailable): {len(progress['skipped'])}")
        print(f"Progress saved to: {progress_path}")


if __name__ == "__main__":
    main()
