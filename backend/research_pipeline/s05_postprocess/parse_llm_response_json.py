#!/usr/bin/env python3
"""
Extract and parse the response section from LLM JSON outputs.

Supports raw and normalized payload shapes, including:
- already-normalized ``response`` arrays
- OpenRouter-style payloads with ``raw_completion``
- NVIDIA-style payloads with ``output``

Can process a single JSON file or batch-process ``*_part_*.json`` files
within a directory tree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator

from backend.llm_io.discovery import iter_llm_part_json_files
from backend.llm_io.payloads import extract_json_from_text, normalize_llm_payload


def find_llm_output_files(root_path: Path) -> Iterator[Path]:
    """Find part JSON files under the given path."""
    return iter_llm_part_json_files(root_path)


def process_file(input_path: str | Path, output_path: str | Path | None = None) -> dict:
    """Process one JSON payload and normalize its response format."""
    input_path = Path(input_path)
    input_data = json.loads(input_path.read_text(encoding="utf-8"))

    raw_response = input_data.get("response")
    if isinstance(raw_response, (list, dict)):
        print(f"Skipping {input_path}: already processed")
        if output_path and Path(output_path) != input_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(input_data, indent=2, ensure_ascii=False), encoding="utf-8")
        return input_data

    output = normalize_llm_payload(input_data)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Output written to: {output_path}")

    return output


def process_batch(input_dir: str | Path, output_dir: str | Path | None = None, dry_run: bool = False) -> dict:
    """Batch-process all matching part JSON files under a path."""
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    results = {"success": 0, "failed": 0, "skipped": 0, "errors": []}
    for json_file in find_llm_output_files(input_dir):
        try:
            if output_dir:
                output_dir_path = Path(output_dir)
                if input_dir.is_file():
                    out_file = output_dir_path / json_file.name
                else:
                    out_file = output_dir_path / json_file.relative_to(input_dir)
            else:
                out_file = json_file

            if dry_run:
                print(f"Would process: {json_file} -> {out_file}")
                results["skipped"] += 1
            else:
                process_file(json_file, out_file)
                results["success"] += 1
                print(f"Processed: {json_file}")
        except Exception as exc:  # noqa: BLE001
            results["failed"] += 1
            results["errors"].append({"file": str(json_file), "error": str(exc)})
            print(f"Error processing {json_file}: {exc}", file=sys.stderr)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract and parse the response section from JSON files. "
            "Can process single files or batch process llm_output folders."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single file
  %(prog)s input.json -o output.json

  # Batch process all part files in a directory tree
  %(prog)s data/1-100/ -o processed_data/1-100/

  # Batch process and overwrite original files
  %(prog)s data/1-100/

  # Dry run
  %(prog)s data/1-100/ --dry-run
        """,
    )
    parser.add_argument("input", help="Input JSON file path or directory containing llm_output folders")
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON file path or directory for batch output (optional, overwrites input if not specified)",
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty print output to stdout (single file mode only)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be processed without processing")
    parser.add_argument("--batch", action="store_true", help="Force batch mode even if input is a file")
    args = parser.parse_args()

    input_path = Path(args.input)
    try:
        is_batch = args.batch or input_path.is_dir()
        if is_batch:
            results = process_batch(args.input, args.output, args.dry_run)
            print(
                f"\nSummary: {results['success']} succeeded, "
                f"{results['failed']} failed, {results['skipped']} skipped"
            )
            if results["errors"]:
                print("\nErrors:")
                for err in results["errors"][:10]:
                    print(f"  {err['file']}: {err['error']}")
                if len(results["errors"]) > 10:
                    print(f"  ... and {len(results['errors']) - 10} more")
            sys.exit(1 if results["failed"] > 0 else 0)

        result = process_file(args.input, args.output)
        if not args.output:
            if args.pretty:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print(json.dumps(result, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
