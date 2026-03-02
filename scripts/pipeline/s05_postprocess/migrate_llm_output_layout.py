"""Migrate existing llm_output JSON files into a model-name subdirectory.

Moves any JSON files sitting directly in llm_output/ directories into
llm_output/<model_name>/, so they conform to the new per-model layout
used by run_openrouter_inference.py.

Usage:
    # Dry run (preview what would be moved)
    python scripts/pipeline/s05_postprocess/migrate_llm_output_layout.py --dry-run

    # Actually move the files
    python scripts/pipeline/s05_postprocess/migrate_llm_output_layout.py

    # Use a different model name
    python scripts/pipeline/s05_postprocess/migrate_llm_output_layout.py --model "other/model-name"
"""
import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "z-ai/glm-5"

SEARCH_DIRS = [
    PROJECT_ROOT / "processed_data",
    PROJECT_ROOT / "processed_output",
]


def sanitize_model_name(model: str) -> str:
    """Convert model identifier to a filesystem-safe directory name."""
    return model.replace("/", "_")


def find_files_to_migrate(search_dirs: list[Path], model: str) -> list[tuple[Path, Path]]:
    """Find JSON files directly in llm_output/ dirs (not already in a subdirectory).
    
    Returns list of (source, destination) tuples.
    """
    model_dir = sanitize_model_name(model)
    moves = []

    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for json_file in sorted(search_dir.rglob("llm_output/*.json")):
            # Skip files already in a subdirectory of llm_output/
            # i.e. llm_output/some_model/file.json — the parent.parent
            # would NOT be named "llm_output"
            if json_file.parent.name != "llm_output":
                continue
            dest = json_file.parent / model_dir / json_file.name
            moves.append((json_file, dest))

    return moves


def main():
    parser = argparse.ArgumentParser(
        description="Migrate llm_output JSON files into a model subdirectory."
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Model name for the subdirectory (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview moves without actually doing them",
    )
    args = parser.parse_args()

    moves = find_files_to_migrate(SEARCH_DIRS, args.model)

    if not moves:
        print("No files to migrate.")
        return

    print(f"Model subdirectory: {sanitize_model_name(args.model)}/")
    print(f"Files to migrate: {len(moves)}")
    print()

    for src, dst in moves:
        rel_src = src.relative_to(PROJECT_ROOT)
        rel_dst = dst.relative_to(PROJECT_ROOT)
        print(f"  {rel_src}  ->  {rel_dst}")

    if args.dry_run:
        print(f"\n(dry run — no files moved)")
        return

    print()
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))

    print(f"Moved {len(moves)} files.")


if __name__ == "__main__":
    main()
