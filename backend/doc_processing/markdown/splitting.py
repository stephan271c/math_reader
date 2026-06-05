"""Split markdown files into chunks while preserving theorem/lemma/proof blocks.

Limitations:
- Link reference definitions may be separated from their references when split
- Footnotes may be separated from their definitions when split
- Does not handle HTML blocks, tables, or complex list structures
- Setext headings after list items may be misidentified (rare edge case)
"""

import argparse
from dataclasses import dataclass
import logging
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from doc_processing.markdown.planning import (
    DEFAULT_CHUNK_LIMIT,
    PROOF_CONTINUATION_KEYWORDS,
    PROTECTED_BLOCK_KEYWORDS,
    PROTECTED_BLOCK_MAX_MULTIPLIER,
    PROTECTED_BLOCK_MAX_PARAGRAPHS,
    THEOREM_LIKE_KEYWORDS,
    LogicalBlockSpan as _TextSpan,
    MarkdownStructure,
    Section,
    build_logical_block_spans,
    classify_protected_paragraph,
    ends_proof,
    parse_markdown_structure,
    split_paragraph_spans,
    split_text_with_protected_block_spans,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplitChunk:
    source_text: str
    source_start: int
    source_end: int
    metadata: dict[str, Any]


def _classify_protected_paragraph(paragraph: str):
    return classify_protected_paragraph(paragraph)


def _ends_proof(paragraph: str) -> bool:
    return ends_proof(paragraph)


def parse_markdown_text(text: str) -> List[Section]:
    return parse_markdown_structure(text).sections


def parse_markdown(file_path: Union[str, Path]) -> List[Section]:
    return parse_markdown_text(Path(file_path).read_text(encoding="utf-8"))


def _split_paragraph_spans(text: str) -> list[_TextSpan]:
    return split_paragraph_spans(text)


def _build_logical_block_spans(text: str, limit: int) -> list[_TextSpan]:
    return build_logical_block_spans(text, limit=limit, log=logger)


def _split_text_with_protected_block_spans(
    text: str,
    limit: int,
    *,
    base_offset: int = 0,
    structure=None,
    blocks=None,
    start: int = 0,
    end: int | None = None,
) -> list[_TextSpan]:
    return split_text_with_protected_block_spans(
        text,
        limit,
        base_offset=base_offset,
        structure=structure,
        blocks=blocks,
        start=start,
        end=end,
        log=logger,
    )


def _split_legacy_section_body(
    body_text: str, limit: int, *, base_offset: int
) -> list[_TextSpan]:
    return _split_text_with_protected_block_spans(
        body_text, limit, base_offset=base_offset
    )


def _section_heading_prefix(section: Section) -> str:
    heading = section.heading.strip()
    if not heading:
        return ""
    return f"{'#' * max(1, min(section.level, 6))} {heading}"


def _render_section(section: Section, body_override: Optional[str] = None) -> str:
    heading = _section_heading_prefix(section)
    body = body_override if body_override is not None else section.text
    if heading and body:
        return f"{heading}\n\n{body}"
    return heading or body


def _section_source_text(section: Section) -> str:
    if section.source_text is not None:
        return section.source_text
    return _render_section(section)


def _section_metadata(section: Section, *, split_from_section: bool) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "section_heading": section.heading or None,
        "section_level": section.level if section.heading else None,
        "split_from_section": split_from_section,
    }
    if section.heading_start is not None:
        metadata["heading_start"] = section.heading_start
    if section.heading_end is not None:
        metadata["heading_end"] = section.heading_end
    return metadata


def _merge_chunk_metadata(
    left: dict[str, Any], right: dict[str, Any]
) -> dict[str, Any]:
    def section_entry(metadata: dict[str, Any]) -> dict[str, Any] | None:
        heading = metadata.get("section_heading")
        level = metadata.get("section_level")
        if heading is None and level is None:
            return None
        entry: dict[str, Any] = {"section_heading": heading, "section_level": level}
        if "heading_start" in metadata:
            entry["heading_start"] = metadata["heading_start"]
        if "heading_end" in metadata:
            entry["heading_end"] = metadata["heading_end"]
        return entry

    sections: list[dict[str, Any]] = []
    for metadata in (left, right):
        existing = metadata.get("sections")
        if isinstance(existing, list):
            sections.extend(item for item in existing if isinstance(item, dict))
            continue
        entry = section_entry(metadata)
        if entry is not None:
            sections.append(entry)

    merged: dict[str, Any] = {
        "split_from_section": bool(
            left.get("split_from_section") or right.get("split_from_section")
        ),
    }
    if sections:
        merged["sections"] = sections
        if len(sections) == 1:
            merged.update(sections[0])
    return merged


def split_markdown_structure_to_chunks(
    structure: MarkdownStructure, limit: int = DEFAULT_CHUNK_LIMIT
) -> List[SplitChunk]:
    return _split_sections_to_chunks(
        structure.sections,
        limit=limit,
        structure=structure,
        allow_legacy_rescan=False,
    )


def split_sections_to_chunks(
    sections: List[Section], limit: int = DEFAULT_CHUNK_LIMIT
) -> List[SplitChunk]:
    """Legacy adapter for manually constructed or detached markdown sections.

    Parsed markdown should use split_markdown_structure_to_chunks(...) so
    oversized section splitting can reuse the canonical MarkdownStructure.
    """
    return _split_sections_to_chunks(
        sections,
        limit=limit,
        structure=None,
        allow_legacy_rescan=True,
    )


def _split_sections_to_chunks(
    sections: List[Section],
    *,
    limit: int = DEFAULT_CHUNK_LIMIT,
    structure: MarkdownStructure | None,
    allow_legacy_rescan: bool,
) -> List[SplitChunk]:
    if limit <= 0:
        raise ValueError("limit must be positive")

    final_chunks: List[SplitChunk] = []
    current_chunk: SplitChunk | None = None

    def flush_current() -> None:
        nonlocal current_chunk
        if current_chunk is not None:
            final_chunks.append(current_chunk)
            current_chunk = None

    def add_to_current(chunk: SplitChunk) -> None:
        nonlocal current_chunk
        if not chunk.source_text:
            return
        if (
            current_chunk is not None
            and current_chunk.source_end == chunk.source_start
            and chunk.source_end - current_chunk.source_start <= limit
        ):
            current_chunk = SplitChunk(
                source_text=current_chunk.source_text + chunk.source_text,
                source_start=current_chunk.source_start,
                source_end=chunk.source_end,
                metadata=_merge_chunk_metadata(current_chunk.metadata, chunk.metadata),
            )
        else:
            flush_current()
            current_chunk = chunk

    for section in sections:
        source_text = _section_source_text(section)
        source_start = section.source_start
        source_end = section.source_end
        if source_end <= source_start:
            logger.warning(
                "Section %r has invalid or missing source offsets (%d, %d); synthesizing offsets from source text.",
                section.heading,
                source_start,
                source_end,
            )
            source_end = source_start + len(source_text)

        # Section fits in limit - try to combine with current chunk
        if len(source_text) <= limit:
            add_to_current(
                SplitChunk(
                    source_text=source_text,
                    source_start=source_start,
                    source_end=source_end,
                    metadata=_section_metadata(section, split_from_section=False),
                )
            )
            continue

        body_start = section.body_start
        body_end = section.body_end
        if body_end <= body_start:
            logger.warning(
                "Section heading %r (%d chars) exceeds limit (%d); emitting oversized chunk.",
                section.heading,
                len(source_text),
                limit,
            )
            flush_current()
            final_chunks.append(
                SplitChunk(
                    source_text=source_text,
                    source_start=source_start,
                    source_end=source_end,
                    metadata=_section_metadata(section, split_from_section=False),
                )
            )
            continue

        logger.debug(
            "Splitting section %r (chars=%d) with source limit=%d.",
            section.heading,
            len(source_text),
            limit,
        )

        if structure is not None:
            body_chunks = _split_text_with_protected_block_spans(
                structure.text,
                limit,
                blocks=structure.blocks,
                start=body_start,
                end=body_end,
            )
        elif allow_legacy_rescan:
            # Legacy adapter path for manually constructed sections that do not
            # have an explicit MarkdownStructure. Normal parsed markdown flow
            # uses split_markdown_structure_to_chunks(...) and cannot land here.
            body_text = source_text[body_start - source_start : body_end - source_start]
            body_chunks = _split_legacy_section_body(
                body_text,
                limit,
                base_offset=body_start,
            )
        else:
            raise ValueError(
                "MarkdownStructure is required when legacy section rescanning is disabled."
            )
        if not body_chunks:
            flush_current()
            final_chunks.append(
                SplitChunk(
                    source_text=source_text,
                    source_start=source_start,
                    source_end=source_end,
                    metadata=_section_metadata(section, split_from_section=False),
                )
            )
            continue

        for body_chunk in body_chunks:
            add_to_current(
                SplitChunk(
                    source_text=body_chunk.text,
                    source_start=body_chunk.start,
                    source_end=body_chunk.end,
                    metadata=_section_metadata(section, split_from_section=True),
                )
            )

    flush_current()
    return final_chunks


def write_markdown_chunks(
    chunks: List[SplitChunk], output_dir: Union[str, Path], stem: str
) -> List[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for idx, chunk in enumerate(chunks, start=1):
        file_path = output_path / f"{stem}_part_{idx:03d}.md"
        chunk_text = chunk.source_text
        output = chunk_text if chunk_text.endswith("\n") else chunk_text + "\n"
        file_path.write_text(output, encoding="utf-8")
        written.append(file_path)
    return written


def split_markdown_file_to_files(
    input_file: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    limit: int = DEFAULT_CHUNK_LIMIT,
) -> List[Path]:
    input_path = Path(input_file)
    structure = parse_markdown_structure(input_path.read_text(encoding="utf-8"))
    chunks = split_markdown_structure_to_chunks(structure, limit=limit)
    target_dir = Path(output_dir) if output_dir else input_path.parent / "split"
    return write_markdown_chunks(chunks, target_dir, input_path.stem)


def _process_single_file(
    input_path: Path,
    output_dir: Optional[Path],
    limit: int,
    dry_run: bool,
) -> Tuple[int, int]:
    """Process a single markdown file. Returns (files_written, errors)."""
    try:
        structure = parse_markdown_structure(input_path.read_text(encoding="utf-8"))
        chunks = split_markdown_structure_to_chunks(structure, limit=limit)
        target_dir = output_dir if output_dir else input_path.parent / "split"

        if dry_run:
            print(f"Dry run: {len(chunks)} files would be written to {target_dir}")
            for idx, chunk in enumerate(chunks, start=1):
                path = target_dir / f"{input_path.stem}_part_{idx:03d}.md"
                chunk_text = chunk.source_text
                written_len = (
                    len(chunk_text)
                    if chunk_text.endswith("\n")
                    else len(chunk_text) + 1
                )
                print(
                    f"  {path} ({len(chunk_text)} chars raw, {written_len} chars written)"
                )
            return len(chunks), 0

        written_files = write_markdown_chunks(chunks, target_dir, input_path.stem)
        print(f"Wrote {len(written_files)} files to {target_dir}")
        return len(written_files), 0
    except FileNotFoundError:
        logger.error("File not found: %s", input_path)
    except ValueError as exc:
        logger.error("%s: %s", input_path, exc)
    except Exception:
        logger.exception("Failed to split markdown: %s", input_path)
    return 0, 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Split a markdown file into chunks without splitting theorem/lemma/proof-style blocks."
    )
    parser.add_argument("input_path", help="Path to input .md file or directory")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_CHUNK_LIMIT,
        help=f"Maximum characters per output file (default: {DEFAULT_CHUNK_LIMIT})",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for output chunks (default: 'split' subdirectory next to each input file)",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Recursively process all .md files in directory",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show planned chunks without writing"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose logging"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir) if args.output_dir else None

    # Collect files to process
    if input_path.is_dir():
        if not args.recursive:
            logger.error(
                "Input is a directory. Use --recursive to process all .md files."
            )
            return 1
        md_files = sorted(input_path.rglob("*.md"))
        if not md_files:
            logger.error("No .md files found in %s", input_path)
            return 1
        print(f"Found {len(md_files)} markdown files to process.")
    elif input_path.is_file():
        md_files = [input_path]
    else:
        logger.error("Path does not exist: %s", input_path)
        return 1

    total_written = 0
    total_errors = 0

    for md_file in md_files:
        # For recursive mode, output to split/ next to each file unless --output-dir specified
        file_output_dir = output_dir if output_dir else None
        written, errors = _process_single_file(
            md_file, file_output_dir, args.limit, args.dry_run
        )
        total_written += written
        total_errors += errors

    if len(md_files) > 1:
        print(f"\nTotal: {total_written} files written, {total_errors} errors.")

    return 1 if total_errors > 0 else 0


__all__ = [
    "DEFAULT_CHUNK_LIMIT",
    "PROOF_CONTINUATION_KEYWORDS",
    "PROTECTED_BLOCK_KEYWORDS",
    "PROTECTED_BLOCK_MAX_MULTIPLIER",
    "PROTECTED_BLOCK_MAX_PARAGRAPHS",
    "Section",
    "SplitChunk",
    "THEOREM_LIKE_KEYWORDS",
    "main",
    "parse_markdown",
    "parse_markdown_structure",
    "parse_markdown_text",
    "split_markdown_file_to_files",
    "split_markdown_structure_to_chunks",
    "split_sections_to_chunks",
    "write_markdown_chunks",
]


if __name__ == "__main__":
    sys.exit(main())
