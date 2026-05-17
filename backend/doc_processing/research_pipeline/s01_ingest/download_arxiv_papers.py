#!/usr/bin/env python3
"""
ArXiv Paper Downloader

Downloads PDFs and source files from arXiv for papers listed in a CSV file.
Respects rate limits, is resumable, and organizes files by paper ID.

Rate limit guidelines from arXiv:
- Bursts of 4 requests per second with 1 second sleep between bursts
- Uses export.arxiv.org for programmatic access
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import requests

from project_paths import DATA_ROOT

# URLs for arXiv export server
PDF_URL_TEMPLATE = "https://export.arxiv.org/pdf/{paper_id}"
SRC_URL_TEMPLATE = "https://export.arxiv.org/src/{paper_id}"

# Rate limiting configuration
BURST_SIZE = 4  # Number of requests per burst
BURST_SLEEP = 1.0  # Seconds to sleep between bursts
REQUEST_TIMEOUT = 60  # Timeout for each request in seconds

# Directory structure
BUCKET_SIZE = 100  # Number of papers per bucket folder

# File names
PROGRESS_FILE = "download_progress.json"


def load_papers_from_csv(csv_path: str) -> list[dict]:
    """Load papers from CSV file with their original 1-indexed positions."""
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
    """Load download progress from JSON file."""
    if os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Ensure skipped list exists for backwards compatibility
            if "skipped" not in data:
                data["skipped"] = []
            return data
    return {"completed": [], "failed": [], "skipped": []}


def save_progress(progress_path: str, progress: dict):
    """Save download progress to JSON file."""
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


def download_file(
    url: str, output_path: str, session: requests.Session
) -> tuple[bool, str, bool]:
    """
    Download a file from a URL.

    Returns:
        Tuple of (success: bool, message: str, is_permanent_failure: bool)
        is_permanent_failure is True for 404 errors (retracted/unavailable papers)
    """
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT, stream=True)

        if response.status_code == 200:
            # Check content type to determine what we got
            content_type = response.headers.get("Content-Type", "")

            # Check for withdrawal/error pages (HTML content when expecting binary)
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
            )  # Permanent failure - paper retracted/unavailable
        else:
            return False, f"HTTP {response.status_code}", False
    except requests.exceptions.Timeout:
        return False, "Request timed out", False
    except requests.exceptions.RequestException as e:
        return False, f"Request error: {str(e)}", False


def get_bucket_name(paper_index: int) -> str:
    """
    Get the bucket folder name for a paper based on its 1-indexed position.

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
    """
    Download PDF and source files for a paper.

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
    # Create nested folder structure: data_dir/bucket/paper_id
    bucket_name = get_bucket_name(paper_index)
    paper_dir = Path(data_dir) / bucket_name / paper_id.replace("/", "_")
    paper_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "id": paper_id,
        "pdf": {"success": False, "message": "", "permanent": False},
        "src": {"success": False, "message": "", "permanent": False},
    }
    requests_made = 0

    # Download PDF unless running in source-only mode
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
                # Remove partially downloaded file
                pdf_path.unlink()

    # Download source (usually .tar.gz but sometimes .gz or plain .tex)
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
            # Remove partially downloaded file
            src_path.unlink()

    # Completion criteria depends on mode:
    # - default: both PDF and source must be available
    # - src-only: source must be available
    if src_only:
        overall_success = result["src"]["success"]
        is_permanent_failure = (
            not result["src"]["success"] and result["src"]["permanent"]
        )
    else:
        overall_success = result["pdf"]["success"] and result["src"]["success"]
        # Paper is permanently unavailable if BOTH PDF and source failed with permanent errors
        # (e.g., both returned 404 - paper was retracted)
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

    # Setup paths
    csv_path = Path(args.csv_file)
    data_dir = Path(args.data_dir)
    progress_path = data_dir / PROGRESS_FILE

    # Create data directory
    data_dir.mkdir(parents=True, exist_ok=True)

    # Load papers and progress
    print(f"Loading papers from {csv_path}...")
    papers = load_papers_from_csv(str(csv_path))
    print(f"Found {len(papers)} papers in CSV")
    if args.src_only:
        print("Mode: source-only (PDF downloads disabled)")

    progress = load_progress(str(progress_path))
    completed_ids = set(progress["completed"])
    skipped_ids = set(progress["skipped"])  # Permanently unavailable papers
    # Failed papers are always retried automatically

    print(f"Previously completed: {len(completed_ids)}")
    print(f"Previously skipped (unavailable/retracted): {len(skipped_ids)}")
    print(f"Previously failed (will retry): {len(progress['failed'])}")

    # Filter papers to download (completed and skipped papers are not retried, failed papers are)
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

    # Create session for connection pooling
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "ArXiv Research Paper Downloader (https://arxiv.org/)"}
    )

    # Download papers with rate limiting
    request_count = 0
    successful = 0
    failed = 0

    try:
        for i, paper in enumerate(papers_to_download):
            paper_id = paper["id"]
            # Use the original index from the CSV (1-indexed) for bucket calculation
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

            # Count only actual HTTP requests (skip existing files)
            request_count += requests_made

            # Update progress (remove from failed list if retrying)
            if paper_id in progress["failed"]:
                progress["failed"].remove(paper_id)

            if success:
                progress["completed"].append(paper_id)
                successful += 1
            elif is_permanent_failure:
                # Paper is permanently unavailable (retracted/removed) - skip it
                progress["skipped"].append(paper_id)
                failed += 1
            else:
                progress["failed"].append(paper_id)
                failed += 1

            # Print result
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

            # Save progress periodically
            if (i + 1) % 10 == 0:
                save_progress(str(progress_path), progress)

            # Rate limiting: sleep after each burst
            while request_count >= BURST_SIZE:
                print(
                    f"  [Rate limit: sleeping {BURST_SLEEP}s after {BURST_SIZE} requests...]"
                )
                time.sleep(BURST_SLEEP)
                request_count -= BURST_SIZE

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Saving progress...")
    finally:
        # Save final progress
        save_progress(str(progress_path), progress)
        print("\n--- Summary ---")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total completed: {len(progress['completed'])}")
        print(f"Total skipped (unavailable): {len(progress['skipped'])}")
        print(f"Progress saved to: {progress_path}")


if __name__ == "__main__":
    main()
