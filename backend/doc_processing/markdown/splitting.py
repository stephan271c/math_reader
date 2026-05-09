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
import re
import sys
from pathlib import Path
from typing import Any, List, NamedTuple, Optional, Tuple, Union


PROTECTED_BLOCK_KEYWORDS: Tuple[str, ...] = (
    "Definition", "Notation", "Algorithm", "Example", "Remark", "Assumption",
    "Observation", "Lemma", "Proposition", "Theorem", "Corollary", "Conjecture",
    "Claim", "Problem", "Exercise", "Proof", "Case",
)
# Derive from PROTECTED_BLOCK_KEYWORDS for consistent casing
THEOREM_LIKE_KEYWORDS = frozenset(
    k.lower() for k in ("Lemma", "Proposition", "Theorem", "Corollary", "Conjecture", "Claim")
)
# Keywords that can continue a proof block (e.g., "Case 1:", "Case 2:")
PROOF_CONTINUATION_KEYWORDS = frozenset({"case"})
DEFAULT_CHUNK_LIMIT: int = 30_000
PROTECTED_BLOCK_MAX_MULTIPLIER: int = 3
PROTECTED_BLOCK_MAX_PARAGRAPHS: int = 20

_keyword_pattern = "|".join(re.escape(k) for k in PROTECTED_BLOCK_KEYWORDS)
_ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*(?:#+\s*)?$")
SETEXT_H1_RE = re.compile(r"^=+\s*$")
SETEXT_H2_RE = re.compile(r"^-+\s*$")
PROTECTED_BLOCK_KEYWORD_RE = re.compile(
    rf"^\s*(?:[-*+]\s+)?(?:>\s*)*(?:\*\*|__)?(?:\d+(?:\.\d+)*\.?\s+)?(?P<keyword>{_keyword_pattern})\b",
    re.IGNORECASE,
)
PROOF_END_RE = re.compile(r"(?:\u25a1|\u220e|\\qed\b|Q\.?\s*E\.?\s*D\.?)\s*$", re.IGNORECASE)
THEMATIC_BREAK_RE = re.compile(r"^\s{0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})\s*$")
BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*(?:>\s*)+")

logger = logging.getLogger(__name__)


@dataclass
class Section:
    heading: str
    level: int
    text: str
    source_start: int = 0
    source_end: int = 0
    heading_start: int | None = None
    heading_end: int | None = None
    body_start: int = 0
    body_end: int = 0
    source_text: str | None = None


@dataclass(frozen=True)
class SplitChunk:
    source_text: str
    source_start: int
    source_end: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _TextSpan:
    text: str
    start: int
    end: int
    is_protected: bool = False


class ParagraphInfo(NamedTuple):
    """Pre-computed analysis of a paragraph's first line."""
    keyword: Optional[str]  # Protected block keyword if any
    is_header: bool
    is_fenced: bool
    is_thematic_break: bool


def _opening_fence(line: str) -> Optional[Tuple[str, int]]:
    """Returns (marker_char, marker_len) if line opens a fence, else None.
    
    Per CommonMark spec, fences are recognized with 0-3 leading spaces only.
    Lines with 4+ spaces are indented code blocks, not fences.
    """
    indent = 0
    while indent < len(line) and line[indent] == " ":
        indent += 1
    if indent > 3:
        return None  # 4+ spaces = indented code block, not fences
    # Only spaces are allowed for indentation; tabs before marker are invalid.
    if indent < len(line) and line[indent] == "\t":
        return None
    if indent >= len(line) or line[indent] not in ("`", "~"):
        return None

    marker_char = line[indent]
    marker_len = 0
    while indent + marker_len < len(line) and line[indent + marker_len] == marker_char:
        marker_len += 1
    if marker_len < 3:
        return None

    rest = line[indent + marker_len :]
    # CommonMark: backtick fence info string may not contain backticks.
    if marker_char == "`" and "`" in rest:
        return None
    return (marker_char, marker_len)


def _is_closing_fence(line: str, marker_char: str, marker_len: int) -> bool:
    indent = 0
    while indent < len(line) and line[indent] == " ":
        indent += 1
    if indent > 3:
        return False
    if indent < len(line) and line[indent] == "\t":
        return False

    marker_run = 0
    while indent + marker_run < len(line) and line[indent + marker_run] == marker_char:
        marker_run += 1
    if marker_run < marker_len:
        return False
    rest = line[indent + marker_run :]
    return not rest.strip()


def _normalize_fence_probe(line: str) -> str:
    """Normalize a line for fence detection, stripping blockquote prefixes only."""
    line = BLOCKQUOTE_PREFIX_RE.sub("", line)
    return line


def _first_non_empty_line(text: str) -> str:
    return next((line for line in text.splitlines() if line.strip()), "")


def _analyze_paragraph(paragraph: str) -> ParagraphInfo:
    """Analyze a paragraph's first line for all relevant properties at once."""
    first_line = _first_non_empty_line(paragraph)
    probe = _normalize_fence_probe(first_line)
    
    keyword_match = PROTECTED_BLOCK_KEYWORD_RE.match(first_line)
    keyword = keyword_match.group("keyword").lower() if keyword_match else None
    
    return ParagraphInfo(
        keyword=keyword,
        is_header=_ATX_HEADING_RE.match(first_line) is not None,
        is_fenced=_opening_fence(probe) is not None,
        is_thematic_break=THEMATIC_BREAK_RE.match(first_line) is not None,
    )


def _ends_proof(paragraph: str) -> bool:
    last_line = next((line for line in reversed(paragraph.splitlines()) if line.strip()), "")
    return bool(PROOF_END_RE.search(last_line))


class _FenceTracker:
    """Tracks fenced code block state across lines."""

    def __init__(self) -> None:
        self._marker: Optional[Tuple[str, int]] = None

    @property
    def inside_fence(self) -> bool:
        return self._marker is not None

    def consume(self, line: str) -> bool:
        """Updates fence state for one line; returns True if line is fence-scoped."""
        probe = _normalize_fence_probe(line)
        
        if self._marker is not None:
            if _is_closing_fence(probe, self._marker[0], self._marker[1]):
                self._marker = None
            return True

        opening = _opening_fence(probe)
        if opening:
            self._marker = opening
            return True
        return False


def _parse_atx_heading(line: str) -> Optional[Tuple[int, str]]:
    match = _ATX_HEADING_RE.match(line)
    return (len(match.group(1)), match.group(2).strip()) if match else None


def _iter_source_lines(text: str) -> list[tuple[str, str, int, int]]:
    lines: list[tuple[str, str, int, int]] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        start = offset
        end = start + len(raw_line)
        lines.append((raw_line.rstrip("\r\n"), raw_line, start, end))
        offset = end
    if offset < len(text):
        raw_line = text[offset:]
        lines.append((raw_line.rstrip("\r\n"), raw_line, offset, len(text)))
    return lines


def parse_markdown_text(text: str) -> List[Section]:
    sections: List[Section] = []
    current_heading: Optional[str] = None
    current_level = 1
    current_source_start = 0
    current_heading_start: int | None = None
    current_heading_end: int | None = None
    current_body_start = 0

    def flush_section(source_end: int) -> None:
        text_body = text[current_body_start:source_end].strip("\n")
        if current_heading or text_body:
            sections.append(
                Section(
                    heading=(current_heading or "").strip(),
                    level=max(1, min(current_level, 6)),
                    text=text_body,
                    source_start=current_source_start,
                    source_end=source_end,
                    heading_start=current_heading_start,
                    heading_end=current_heading_end,
                    body_start=current_body_start,
                    body_end=source_end,
                    source_text=text[current_source_start:source_end],
                )
            )

    lines = _iter_source_lines(text)
    index = 0

    # Preserve YAML front matter
    if lines and lines[0][0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx][0].strip() in ("---", "..."):
                index = idx + 1
                current_body_start = 0
                break
        else:
            # No closing delimiter found
            logger.warning("Unclosed YAML front matter; treating as regular content.")

    fence_tracker = _FenceTracker()

    while index < len(lines):
        line, _raw_line, line_start, line_end = lines[index]

        if fence_tracker.consume(line):
            index += 1
            continue

        atx_heading = _parse_atx_heading(line)
        if atx_heading:
            flush_section(line_start)
            current_level, current_heading = atx_heading
            current_source_start = line_start
            current_heading_start = line_start
            current_heading_end = line_end
            current_body_start = line_end
            index += 1
            continue

        # Check for setext headings
        if index + 1 < len(lines) and line.strip():
            next_line = lines[index + 1][0]
            setext_level = 1 if SETEXT_H1_RE.match(next_line) else (2 if SETEXT_H2_RE.match(next_line) else 0)
            if setext_level:
                flush_section(line_start)
                current_level = setext_level
                current_heading = line.strip()
                current_source_start = line_start
                current_heading_start = line_start
                current_heading_end = lines[index + 1][3]
                current_body_start = current_heading_end
                index += 2
                continue

        index += 1

    flush_section(len(text))
    return sections


def parse_markdown(file_path: Union[str, Path]) -> List[Section]:
    return parse_markdown_text(Path(file_path).read_text(encoding="utf-8"))


def _split_paragraph_spans(text: str) -> list[_TextSpan]:
    if not text.strip():
        return []

    paragraphs: list[_TextSpan] = []
    current_start: int | None = None
    current_end = 0
    fence_tracker = _FenceTracker()

    def flush_current() -> None:
        nonlocal current_start, current_end
        if current_start is not None and current_end > current_start:
            paragraphs.append(_TextSpan(text[current_start:current_end], current_start, current_end))
        current_start = None
        current_end = 0

    for line, _raw_line, line_start, line_end in _iter_source_lines(text):
        was_inside_fence = fence_tracker.inside_fence
        is_fence_scoped = fence_tracker.consume(line)
        now_inside_fence = fence_tracker.inside_fence

        if is_fence_scoped:
            if not was_inside_fence and now_inside_fence and current_start is not None:
                flush_current()
            if current_start is None:
                current_start = line_start
            current_end = line_end
            if was_inside_fence and not now_inside_fence:
                flush_current()
            continue

        if not line.strip():
            flush_current()
            continue

        if current_start is None:
            current_start = line_start
        current_end = line_end

    flush_current()
    return paragraphs


def _build_logical_block_spans(text: str, limit: int) -> list[_TextSpan]:
    paragraphs = _split_paragraph_spans(text)
    if not paragraphs:
        return []

    blocks: list[_TextSpan] = []
    protected_buffer: list[_TextSpan] = []
    protected_start_keyword: Optional[str] = None
    in_proof = False
    size_limit = limit * PROTECTED_BLOCK_MAX_MULTIPLIER

    def protected_len() -> int:
        if not protected_buffer:
            return 0
        return protected_buffer[-1].end - protected_buffer[0].start

    def flush_protected() -> None:
        nonlocal protected_buffer, protected_start_keyword, in_proof
        if protected_buffer:
            start = protected_buffer[0].start
            end = protected_buffer[-1].end
            logger.debug(
                "Flushing protected buffer (%d paragraphs, %d chars).",
                len(protected_buffer),
                end - start,
            )
            blocks.append(_TextSpan(text[start:end], start, end, True))
            protected_buffer, protected_start_keyword, in_proof = [], None, False

    def check_limits_and_flush(next_paragraph: _TextSpan | None = None) -> bool:
        if not protected_buffer:
            return False

        projected_len = protected_len()
        projected_count = len(protected_buffer)
        if next_paragraph is not None:
            projected_len = next_paragraph.end - protected_buffer[0].start
            projected_count += 1

        if in_proof:
            if projected_len <= size_limit:
                return False
        else:
            if projected_len <= size_limit and projected_count <= PROTECTED_BLOCK_MAX_PARAGRAPHS:
                return False

        logger.warning(
            "Protected block starting with %r reached %d chars across %d paragraphs; flushing.",
            protected_buffer[0].text.replace("\n", " ")[:80],
            protected_len(),
            len(protected_buffer),
        )
        flush_protected()
        return True

    for paragraph in paragraphs:
        info = _analyze_paragraph(paragraph.text)

        if info.is_thematic_break or info.is_header:
            flush_protected()
            blocks.append(paragraph)
            continue

        if info.is_fenced:
            flush_protected()
            blocks.append(_TextSpan(paragraph.text, paragraph.start, paragraph.end, True))
            continue

        if info.keyword:
            can_continue = False
            if protected_buffer:
                if protected_start_keyword in THEOREM_LIKE_KEYWORDS:
                    if info.keyword == "proof" or info.keyword in PROOF_CONTINUATION_KEYWORDS:
                        can_continue = True
                if protected_start_keyword == "proof" and info.keyword in PROOF_CONTINUATION_KEYWORDS:
                    can_continue = True

            if can_continue and not check_limits_and_flush(paragraph):
                if info.keyword == "proof":
                    in_proof = True
                protected_buffer.append(paragraph)
                if _ends_proof(paragraph.text):
                    flush_protected()
                continue

            flush_protected()
            protected_start_keyword = info.keyword
            in_proof = info.keyword == "proof"
            protected_buffer.append(paragraph)
            if _ends_proof(paragraph.text):
                flush_protected()
            continue

        if protected_buffer:
            if check_limits_and_flush(paragraph):
                blocks.append(paragraph)
            else:
                protected_buffer.append(paragraph)
                if _ends_proof(paragraph.text):
                    flush_protected()
        else:
            blocks.append(paragraph)

    flush_protected()
    return blocks


def _split_text_with_protected_block_spans(text: str, limit: int, *, base_offset: int = 0) -> list[_TextSpan]:
    if not text.strip():
        return []

    blocks = _build_logical_block_spans(text, limit)
    chunks: list[_TextSpan] = []
    current_start: int | None = None
    current_end = 0

    def flush_current() -> None:
        nonlocal current_start, current_end
        if current_start is not None and current_end > current_start:
            chunks.append(
                _TextSpan(
                    text[current_start:current_end],
                    base_offset + current_start,
                    base_offset + current_end,
                )
            )
        current_start = None
        current_end = 0

    for block in blocks:
        block_len = block.end - block.start
        if block_len > limit:
            logger.warning(
                "%s block (%d chars) exceeds limit (%d); emitting oversized chunk.",
                "Protected" if block.is_protected else "Non-protected",
                block_len,
                limit,
            )
            flush_current()
            chunks.append(
                _TextSpan(
                    text[block.start:block.end],
                    base_offset + block.start,
                    base_offset + block.end,
                    block.is_protected,
                )
            )
            continue

        if current_start is None:
            current_start = block.start
            current_end = block.end
            continue

        if block.end - current_start <= limit:
            current_end = block.end
        else:
            flush_current()
            current_start = block.start
            current_end = block.end

    flush_current()
    return chunks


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


def _merge_chunk_metadata(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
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
        "split_from_section": bool(left.get("split_from_section") or right.get("split_from_section")),
    }
    if sections:
        merged["sections"] = sections
        if len(sections) == 1:
            merged.update(sections[0])
    return merged


def split_sections_to_chunks(sections: List[Section], limit: int = DEFAULT_CHUNK_LIMIT) -> List[SplitChunk]:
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
        
        body_text = source_text[body_start - source_start : body_end - source_start]
        body_chunks = _split_text_with_protected_block_spans(body_text, limit, base_offset=body_start)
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


def write_markdown_chunks(chunks: List[SplitChunk], output_dir: Union[str, Path], stem: str) -> List[Path]:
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
    sections = parse_markdown(input_path)
    chunks = split_sections_to_chunks(sections, limit=limit)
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
        sections = parse_markdown(input_path)
        chunks = split_sections_to_chunks(sections, limit=limit)
        target_dir = output_dir if output_dir else input_path.parent / "split"

        if dry_run:
            print(f"Dry run: {len(chunks)} files would be written to {target_dir}")
            for idx, chunk in enumerate(chunks, start=1):
                path = target_dir / f"{input_path.stem}_part_{idx:03d}.md"
                chunk_text = chunk.source_text
                written_len = len(chunk_text) if chunk_text.endswith("\n") else len(chunk_text) + 1
                print(f"  {path} ({len(chunk_text)} chars raw, {written_len} chars written)")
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
        "--limit", type=int, default=DEFAULT_CHUNK_LIMIT,
        help=f"Maximum characters per output file (default: {DEFAULT_CHUNK_LIMIT})",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory for output chunks (default: 'split' subdirectory next to each input file)",
    )
    parser.add_argument(
        "--recursive", "-r", action="store_true",
        help="Recursively process all .md files in directory",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show planned chunks without writing")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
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
            logger.error("Input is a directory. Use --recursive to process all .md files.")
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
        written, errors = _process_single_file(md_file, file_output_dir, args.limit, args.dry_run)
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
    "parse_markdown_text",
    "split_markdown_file_to_files",
    "split_sections_to_chunks",
    "write_markdown_chunks",
]


if __name__ == "__main__":
    sys.exit(main())
