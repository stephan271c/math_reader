"""Convert GLM-5 raw completion JSONs to processed output format.

Reads JSON files from processed_data/*/GLM-5/ directories and converts them
to a flattened format with usage, reasoning, and response fields, writing
output to the corresponding processed_output/*/GLM-5/ directories.

Usage:
    python backend/research_pipeline/s05_postprocess/convert_glm5_output_format.py [--dry-run] [--batch BATCH]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from backend.llm_io.payloads import normalize_llm_payload

REPO_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = REPO_ROOT / "processed_data"
OUTPUT_ROOT = REPO_ROOT / "processed_output"
GLM5_DIRNAME = "GLM-5"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

def convert_file(input_path: Path, output_path: Path, dry_run: bool = False) -> bool:
    """Convert a single GLM-5 JSON file to the processed output format.

    Returns True if successfully converted, False otherwise.
    """
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error("Failed to read %s: %s", input_path, e)
        return False

    try:
        output = normalize_llm_payload(data)
    except ValueError as exc:
        logger.error("Failed to normalize %s: %s", input_path, exc)
        return False

    if dry_run:
        logger.info("[DRY RUN] Would write: %s", output_path)
        return True

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return True


def find_glm5_files(input_root: Path, batch: str | None = None):
    """Find all GLM-5 JSON files under the input root.

    Args:
        input_root: Root directory (processed_data/)
        batch: Optional batch filter (e.g., "1-100")

    Yields:
        (input_path, output_path) tuples
    """
    if batch:
        batch_dirs = [input_root / batch]
    else:
        batch_dirs = sorted(input_root.iterdir())

    for batch_dir in batch_dirs:
        if not batch_dir.is_dir():
            continue

        # Find all GLM-5 directories recursively
        for glm5_dir in sorted(batch_dir.rglob(GLM5_DIRNAME)):
            if not glm5_dir.is_dir():
                continue
            # Check it's under llm_output/
            if glm5_dir.parent.name != "llm_output":
                continue

            for json_file in sorted(glm5_dir.glob("*.json")):
                # Build output path by replacing input root with output root
                relative = json_file.relative_to(input_root)
                output_path = OUTPUT_ROOT / relative
                yield json_file, output_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert GLM-5 raw completion JSONs to processed output format."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be processed without writing files.",
    )
    parser.add_argument(
        "--batch",
        type=str,
        default=None,
        help="Process only a specific batch (e.g., '1-100').",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip files that already exist in output (default).",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_false",
        dest="skip_existing",
        help="Overwrite existing output files.",
    )
    args = parser.parse_args()

    files = list(find_glm5_files(INPUT_ROOT, args.batch))
    logger.info("Found %d GLM-5 JSON files to process", len(files))

    converted = 0
    skipped = 0
    errors = 0

    for input_path, output_path in files:
        if args.skip_existing and output_path.exists():
            skipped += 1
            continue

        if convert_file(input_path, output_path, dry_run=args.dry_run):
            converted += 1
        else:
            errors += 1

    logger.info(
        "Done: %d converted, %d skipped, %d errors (out of %d total)",
        converted,
        skipped,
        errors,
        len(files),
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
