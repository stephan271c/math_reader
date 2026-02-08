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
from typing import List, NamedTuple, Optional, Tuple, Union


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


def parse_markdown_text(text: str) -> List[Section]:
    sections: List[Section] = []
    current_heading: Optional[str] = None
    current_level = 1
    current_text_lines: List[str] = []

    def flush_section() -> None:
        text_body = "\n".join(current_text_lines).strip("\n")
        if current_heading or text_body:
            sections.append(Section(
                heading=(current_heading or "").strip(),
                level=max(1, min(current_level, 6)),
                text=text_body,
            ))

    lines = text.splitlines()
    index = 0

    # Preserve YAML front matter
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() in ("---", "..."):
                current_text_lines.extend(lines[: idx + 1])
                index = idx + 1
                break
        else:
            # No closing delimiter found
            logger.warning("Unclosed YAML front matter; treating as regular content.")

    fence_tracker = _FenceTracker()

    while index < len(lines):
        line = lines[index]

        if fence_tracker.consume(line):
            current_text_lines.append(line)
            index += 1
            continue

        atx_heading = _parse_atx_heading(line)
        if atx_heading:
            flush_section()
            current_level, current_heading = atx_heading
            current_text_lines = []
            index += 1
            continue

        # Check for setext headings
        if index + 1 < len(lines) and line.strip():
            next_line = lines[index + 1]
            setext_level = 1 if SETEXT_H1_RE.match(next_line) else (2 if SETEXT_H2_RE.match(next_line) else 0)
            if setext_level:
                flush_section()
                current_level = setext_level
                current_heading = line.strip()
                current_text_lines = []
                index += 2
                continue

        current_text_lines.append(line)
        index += 1

    flush_section()
    return sections


def parse_markdown(file_path: Union[str, Path]) -> List[Section]:
    return parse_markdown_text(Path(file_path).read_text(encoding="utf-8"))


def _split_paragraphs(text: str) -> List[str]:
    text = text.strip("\n")
    if not text:
        return []

    paragraphs: List[str] = []
    current: List[str] = []
    fence_tracker = _FenceTracker()

    for line in text.splitlines():
        was_inside_fence = fence_tracker.inside_fence
        is_fence_scoped = fence_tracker.consume(line)
        now_inside_fence = fence_tracker.inside_fence

        if is_fence_scoped:
            # Opening fences start a new block, even without a preceding blank line.
            if not was_inside_fence and now_inside_fence and current:
                paragraphs.append("\n".join(current))
                current = []
            current.append(line)
            # Closing fences terminate a fence block immediately.
            if was_inside_fence and not now_inside_fence:
                paragraphs.append("\n".join(current))
                current = []
            continue

        if not line.strip():
            if current:
                paragraphs.append("\n".join(current))
                current = []
            continue

        current.append(line)

    if current:
        paragraphs.append("\n".join(current))
    return paragraphs

def _build_logical_blocks(text: str, limit: int) -> List[Tuple[str, bool]]:
    """Build logical blocks from text, marking protected blocks.
    
    Returns list of (block_text, is_protected) tuples.
    """
    paragraphs = [p for p in _split_paragraphs(text) if p]
    if not paragraphs:
        return []

    blocks: List[Tuple[str, bool]] = []
    protected_buffer: List[str] = []
    protected_len = 0
    protected_start_keyword: Optional[str] = None
    in_proof: bool = False  # Track if we're inside a proof block
    size_limit = limit * PROTECTED_BLOCK_MAX_MULTIPLIER

    def flush_protected() -> None:
        nonlocal protected_buffer, protected_len, protected_start_keyword, in_proof
        if protected_buffer:
            logger.debug("Flushing protected buffer (%d paragraphs, %d chars).",
                        len(protected_buffer), protected_len)
            blocks.append(("\n\n".join(protected_buffer), True))
            protected_buffer, protected_len, protected_start_keyword, in_proof = [], 0, None, False

    def append_protected(paragraph: str) -> None:
        nonlocal protected_len
        protected_len += (2 + len(paragraph)) if protected_buffer else len(paragraph)
        protected_buffer.append(paragraph)

    def check_limits_and_flush(next_para_len: int = 0) -> bool:
        """Returns True if buffer was flushed due to exceeding limits.
        
        When inside a proof block, only enforce the character size limit,
        not the paragraph count limit. Proofs can legitimately span many paragraphs.
        """
        if not protected_buffer:
            return False
        projected_len = protected_len + (2 + next_para_len if next_para_len else 0)
        projected_count = len(protected_buffer) + (1 if next_para_len else 0)

        # Inside proof: only enforce size limit, not paragraph count
        if in_proof:
            if projected_len <= size_limit:
                return False
        else:
            if projected_len <= size_limit and projected_count <= PROTECTED_BLOCK_MAX_PARAGRAPHS:
                return False

        logger.warning(
            "Protected block starting with %r reached %d chars across %d paragraphs; flushing.",
            protected_buffer[0].replace("\n", " ")[:80], protected_len, len(protected_buffer),
        )
        flush_protected()
        return True

    for paragraph in paragraphs:
        info = _analyze_paragraph(paragraph)

        # Thematic breaks and headers always break the flow.
        if info.is_thematic_break or info.is_header:
            flush_protected()
            blocks.append((paragraph, False))
            continue

        # Fenced blocks are protected but standalone.
        if info.is_fenced:
            flush_protected()
            blocks.append((paragraph, True))
            continue

        # Handle protected block starts and keyword-based continuation.
        if info.keyword:
            can_continue = False
            if protected_buffer:
                # Keep theorem-like statement + proof + case together.
                if protected_start_keyword in THEOREM_LIKE_KEYWORDS:
                    if info.keyword == "proof" or info.keyword in PROOF_CONTINUATION_KEYWORDS:
                        can_continue = True
                # Standalone proof blocks also continue with case paragraphs.
                if protected_start_keyword == "proof" and info.keyword in PROOF_CONTINUATION_KEYWORDS:
                    can_continue = True

            if can_continue and not check_limits_and_flush(len(paragraph)):
                # Mark that we're now inside a proof
                if info.keyword == "proof":
                    in_proof = True
                append_protected(paragraph)
                if _ends_proof(paragraph):
                    flush_protected()
                continue

            flush_protected()
            protected_start_keyword = info.keyword
            # Set in_proof if starting a proof block
            in_proof = (info.keyword == "proof")
            append_protected(paragraph)
            if _ends_proof(paragraph):
                flush_protected()
            continue

        # Continue protected block or emit regular paragraph.
        if protected_buffer:
            if check_limits_and_flush(len(paragraph)):
                blocks.append((paragraph, False))
            else:
                append_protected(paragraph)
                if _ends_proof(paragraph):
                    flush_protected()
        else:
            blocks.append((paragraph, False))

    flush_protected()
    return blocks


def _split_text_with_protected_blocks(text: str, limit: int) -> List[str]:
    text = text.strip("\n")
    if not text:
        return []

    blocks = _build_logical_blocks(text, limit)
    chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    for block_text, is_protected in blocks:
        block_len = len(block_text)

        # Oversized blocks stay atomic
        if block_len > limit:
            logger.warning(
                "%s block (%d chars) exceeds limit (%d); emitting oversized chunk.",
                "Protected" if is_protected else "Non-protected", block_len, limit,
            )
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts, current_len = [], 0
            chunks.append(block_text)
            continue

        # Try to fit in current chunk
        if current_parts and current_len + 2 + block_len <= limit:
            current_parts.append(block_text)
            current_len += 2 + block_len
        else:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
            current_parts = [block_text]
            current_len = block_len

    if current_parts:
        chunks.append("\n\n".join(current_parts))
    return chunks or [""]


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


def split_sections_to_chunks(sections: List[Section], limit: int = DEFAULT_CHUNK_LIMIT) -> List[str]:
    if limit <= 0:
        raise ValueError("limit must be positive")

    final_chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            final_chunks.append("\n\n".join(current_parts))
            current_parts = []
            current_len = 0

    def add_to_current(text: str) -> None:
        nonlocal current_len
        text_len = len(text)
        if current_parts and current_len + 2 + text_len <= limit:
            current_parts.append(text)
            current_len += 2 + text_len
        else:
            flush_current()
            current_parts.append(text)
            current_len = text_len

    for section in sections:
        rendered = _render_section(section)
        
        # Section fits in limit - try to combine with current chunk
        if len(rendered) <= limit:
            add_to_current(rendered)
            continue

        # Section too large - split its body
        heading = _section_heading_prefix(section)
        overhead = len(heading) + 2 if heading else 0
        body_limit = limit - overhead
        if body_limit <= 0:
            raise ValueError("Heading is longer than chunk limit; increase --limit.")

        logger.debug("Splitting section %r (chars=%d) with body limit=%d.",
                    section.heading, len(rendered), body_limit)
        
        for body_chunk in _split_text_with_protected_blocks(section.text, body_limit):
            section_text = _render_section(section, body_override=body_chunk)
            add_to_current(section_text)

    flush_current()
    return final_chunks


def write_markdown_chunks(chunks: List[str], output_dir: Union[str, Path], stem: str) -> List[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for idx, chunk in enumerate(chunks, start=1):
        file_path = output_path / f"{stem}_part_{idx:03d}.md"
        output = chunk if chunk.endswith("\n") else chunk + "\n"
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
                written_len = len(chunk) if chunk.endswith("\n") else len(chunk) + 1
                print(f"  {path} ({len(chunk)} chars raw, {written_len} chars written)")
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


if __name__ == "__main__":
    sys.exit(main())
