import argparse
from dataclasses import dataclass
import logging
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union


PROTECTED_BLOCK_KEYWORDS: Tuple[str, ...] = (
    "Definition",
    "Example",
    "Remark",
    "Lemma",
    "Proposition",
    "Theorem",
    "Corollary",
    "Conjecture",
    "Claim",
    "Problem",
    "Exercise",
    "Proof",
)
THEOREM_LIKE_KEYWORDS = frozenset({"lemma", "proposition", "theorem", "corollary", "conjecture", "claim"})
DEFAULT_CHUNK_LIMIT: int = 30_000
PROTECTED_BLOCK_MAX_MULTIPLIER: int = 3
PROTECTED_BLOCK_MAX_PARAGRAPHS: int = 8
_keyword_pattern = "|".join(re.escape(k) for k in PROTECTED_BLOCK_KEYWORDS)
_ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*(?:#+\s*)?$")
SETEXT_H1_RE = re.compile(r"^=+\s*$")
SETEXT_H2_RE = re.compile(r"^-+\s*$")
PROTECTED_BLOCK_START_RE = re.compile(
    rf"^\s*(?:[-*+]\s+)?(?:>\s*)?(?:\*\*|__)?(?:\d+(?:\.\d+)*\.?\s+)?(?:{_keyword_pattern})\b",
    re.IGNORECASE,
)
PROTECTED_BLOCK_KEYWORD_RE = re.compile(
    rf"^\s*(?:[-*+]\s+)?(?:>\s*)?(?:\*\*|__)?(?:\d+(?:\.\d+)*\.?\s+)?(?P<keyword>{_keyword_pattern})\b",
    re.IGNORECASE,
)
PROOF_END_RE = re.compile(r"(?:\u25a1|\u220e|\\qed\b|Q\.?\s*E\.?\s*D\.?)", re.IGNORECASE)
THEMATIC_BREAK_RE = re.compile(r"^\s{0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})\s*$")
BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*(?:>\s*)+")

logger = logging.getLogger(__name__)


@dataclass
class Section:
    heading: str
    level: int
    text: str


class _FenceTracker:
    """Tracks fenced code block state across lines."""

    def __init__(self) -> None:
        self._marker_char: Optional[str] = None
        self._marker_len: int = 0

    @property
    def inside_fence(self) -> bool:
        return self._marker_char is not None

    def consume(self, probe_line: str) -> bool:
        """Updates fence state for one line and reports if line is fence-scoped."""
        if self._marker_char is not None:
            if _is_closing_fence(probe_line, self._marker_char, self._marker_len):
                self._marker_char = None
                self._marker_len = 0
            return True

        opening = _opening_fence(probe_line)
        if opening is None:
            return False
        self._marker_char, self._marker_len = opening
        return True


def _opening_fence(line: str) -> Optional[Tuple[str, int]]:
    line = line.lstrip()
    if len(line) < 3:
        return None

    marker_char = line[0]
    if marker_char not in ("`", "~"):
        return None

    marker_len = 0
    for char in line:
        if char != marker_char:
            break
        marker_len += 1

    if marker_len < 3:
        return None
    return marker_char, marker_len


def _normalize_fence_probe(line: str) -> str:
    return BLOCKQUOTE_PREFIX_RE.sub("", line).lstrip()


def _first_non_empty_line(paragraph: str) -> str:
    return next((line for line in paragraph.splitlines() if line.strip()), "")


def _match_atx_heading(line: str) -> Optional[re.Match[str]]:
    return _ATX_HEADING_RE.match(line)


def _parse_atx_heading(line: str) -> Optional[Tuple[int, str]]:
    match = _match_atx_heading(line)
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip()


def _protected_block_keyword_from_line(line: str) -> Optional[str]:
    match = PROTECTED_BLOCK_KEYWORD_RE.match(line)
    if not match:
        return None
    return match.group("keyword").lower()


def _is_closing_fence(line: str, marker_char: str, marker_len: int) -> bool:
    line = line.lstrip()
    if len(line) < marker_len:
        return False
    if not line.startswith(marker_char * marker_len):
        return False

    closing_len = 0
    for char in line:
        if char == marker_char:
            closing_len += 1
        else:
            break

    if closing_len < marker_len:
        return False
    return not line[closing_len:].strip()


def parse_markdown_text(text: str) -> List[Section]:
    sections: List[Section] = []
    current_heading: Optional[str] = None
    current_level = 1
    current_text_lines: List[str] = []

    def process_chunk(heading: Optional[str], level: int, text_lines: List[str]) -> None:
        text_body = "\n".join(text_lines).strip("\n")
        if not heading and not text_body:
            return
        sections.append(
            Section(
                heading=heading.strip() if heading else "",
                level=max(1, min(level, 6)),
                text=text_body,
            )
        )

    lines = text.splitlines()
    index = 0

    # Preserve YAML front matter in the pre-heading text chunk.
    if lines and lines[0].strip() == "---":
        end_index = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() in ("---", "..."):
                end_index = idx
                break
        if end_index is not None:
            current_text_lines.extend(lines[: end_index + 1])
            index = end_index + 1

    fence_tracker = _FenceTracker()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        fence_probe = _normalize_fence_probe(line)

        if fence_tracker.consume(fence_probe):
            current_text_lines.append(line)
            index += 1
            continue

        atx_heading = _parse_atx_heading(line)
        if atx_heading:
            process_chunk(current_heading, current_level, current_text_lines)
            current_level, current_heading = atx_heading
            current_text_lines = []
            index += 1
            continue

        if index + 1 < len(lines) and line.strip():
            next_line = lines[index + 1]
            # Intentionally prioritize setext parsing over thematic-break detection
            # at this stage because this routine is responsible for section extraction.
            if SETEXT_H1_RE.match(next_line):
                process_chunk(current_heading, current_level, current_text_lines)
                current_level = 1
                current_heading = line.strip()
                current_text_lines = []
                index += 2
                continue
            if SETEXT_H2_RE.match(next_line):
                process_chunk(current_heading, current_level, current_text_lines)
                current_level = 2
                current_heading = line.strip()
                current_text_lines = []
                index += 2
                continue

        current_text_lines.append(line)
        index += 1

    process_chunk(current_heading, current_level, current_text_lines)
    return sections


def parse_markdown(file_path: Union[str, Path]) -> List[Section]:
    text = Path(file_path).read_text(encoding="utf-8")
    return parse_markdown_text(text)


def _split_paragraphs(text: str) -> List[str]:
    text = text.strip("\n")
    if not text:
        return [""]

    paragraphs: List[str] = []
    current: List[str] = []
    fence_tracker = _FenceTracker()

    for raw_line in text.splitlines():
        line = raw_line
        stripped = line.strip()
        fence_probe = _normalize_fence_probe(line)

        if fence_tracker.consume(fence_probe):
            current.append(line)
            continue

        if not fence_tracker.inside_fence and not stripped:
            if current:
                paragraphs.append("\n".join(current))
                current = []
            continue

        current.append(line)

    if current:
        paragraphs.append("\n".join(current))

    return paragraphs if paragraphs else [""]


def _starts_protected_block(paragraph: str) -> bool:
    first_non_empty_line = _first_non_empty_line(paragraph)
    return bool(PROTECTED_BLOCK_START_RE.match(first_non_empty_line))


def _protected_block_keyword(paragraph: str) -> Optional[str]:
    first_non_empty_line = _first_non_empty_line(paragraph)
    return _protected_block_keyword_from_line(first_non_empty_line)


def _starts_header(paragraph: str) -> bool:
    first_non_empty_line = _first_non_empty_line(paragraph)
    return _parse_atx_heading(first_non_empty_line) is not None


def _ends_proof(paragraph: str) -> bool:
    last_non_empty_line = next((line for line in reversed(paragraph.splitlines()) if line.strip()), "")
    return bool(PROOF_END_RE.search(last_non_empty_line))


def _is_thematic_break(paragraph: str) -> bool:
    first_non_empty_line = _first_non_empty_line(paragraph)
    return bool(THEMATIC_BREAK_RE.match(first_non_empty_line))


def _is_fenced_block(paragraph: str) -> bool:
    first_non_empty_line = _first_non_empty_line(paragraph)
    probe = _normalize_fence_probe(first_non_empty_line)
    return _opening_fence(probe) is not None


def _build_logical_blocks(text: str, limit: int) -> List[Tuple[str, bool]]:
    paragraphs = [p for p in _split_paragraphs(text) if p]
    if not paragraphs:
        return []

    blocks: List[Tuple[str, bool]] = []
    protected_buffer: List[str] = []
    protected_buffer_len = 0
    protected_buffer_start_keyword: Optional[str] = None

    def flush_protected_buffer() -> None:
        nonlocal protected_buffer, protected_buffer_len, protected_buffer_start_keyword
        if protected_buffer:
            logger.debug(
                "Flushing protected buffer (%d paragraphs, %d chars).",
                len(protected_buffer),
                protected_buffer_len,
            )
            blocks.append(("\n\n".join(protected_buffer), True))
            protected_buffer = []
            protected_buffer_len = 0
            protected_buffer_start_keyword = None

    def append_protected_paragraph(paragraph: str) -> None:
        nonlocal protected_buffer_len
        if protected_buffer:
            protected_buffer_len += 2 + len(paragraph)
        else:
            protected_buffer_len = len(paragraph)
        protected_buffer.append(paragraph)

    def flush_if_protected_buffer_stuck(reason: str) -> None:
        if not protected_buffer:
            return

        accumulated = protected_buffer_len
        paragraph_count = len(protected_buffer)
        size_limit = limit * PROTECTED_BLOCK_MAX_MULTIPLIER
        if accumulated <= size_limit and paragraph_count < PROTECTED_BLOCK_MAX_PARAGRAPHS:
            return

        preview = protected_buffer[0].replace("\n", " ")[:80]
        logger.warning(
            (
                "Protected block starting with %r reached %d chars across %d paragraphs "
                "without proof end; flushing (%s)."
            ),
            preview,
            accumulated,
            paragraph_count,
            reason,
        )
        flush_protected_buffer()

    def would_exceed_protected_limits(next_paragraph: str) -> bool:
        if not protected_buffer:
            return False
        size_limit = limit * PROTECTED_BLOCK_MAX_MULTIPLIER
        projected_chars = protected_buffer_len + 2 + len(next_paragraph)
        projected_paragraphs = len(protected_buffer) + 1
        return (
            projected_chars > size_limit
            or projected_paragraphs > PROTECTED_BLOCK_MAX_PARAGRAPHS
        )

    for paragraph in paragraphs:
        first_non_empty_line = _first_non_empty_line(paragraph)
        paragraph_keyword = _protected_block_keyword_from_line(first_non_empty_line)
        is_protected_start = paragraph_keyword is not None
        is_header = _parse_atx_heading(first_non_empty_line) is not None
        is_fenced = _opening_fence(_normalize_fence_probe(first_non_empty_line)) is not None
        is_thematic_break = bool(THEMATIC_BREAK_RE.match(first_non_empty_line))

        if is_thematic_break:
            flush_protected_buffer()
            blocks.append((paragraph, False))
            continue

        if is_header:
            flush_protected_buffer()
            blocks.append((paragraph, False))
            continue

        if is_fenced:
            flush_protected_buffer()
            blocks.append((paragraph, True))
            continue

        if is_protected_start:
            # Keep theorem-like statements and their following proof in one atomic block.
            if (
                protected_buffer
                and paragraph_keyword == "proof"
                and protected_buffer_start_keyword in THEOREM_LIKE_KEYWORDS
            ):
                if would_exceed_protected_limits(paragraph):
                    flush_if_protected_buffer_stuck("prospective size/count threshold")
                append_protected_paragraph(paragraph)
                flush_if_protected_buffer_stuck("post-append size/count threshold")
                if _ends_proof(paragraph):
                    flush_protected_buffer()
                continue

            flush_protected_buffer()
            protected_buffer_start_keyword = paragraph_keyword
            append_protected_paragraph(paragraph)
            if _ends_proof(paragraph):
                flush_protected_buffer()
            continue

        if protected_buffer:
            if would_exceed_protected_limits(paragraph):
                flush_if_protected_buffer_stuck("prospective size/count threshold")
                if not protected_buffer:
                    blocks.append((paragraph, False))
                    continue

            append_protected_paragraph(paragraph)
            flush_if_protected_buffer_stuck("post-append size/count threshold")
            if _ends_proof(paragraph):
                flush_protected_buffer()
            continue

        blocks.append((paragraph, False))

    flush_protected_buffer()
    return blocks


def _split_text_with_protected_blocks(text: str, limit: int) -> List[str]:
    text = text.strip("\n")
    if not text:
        return [""]

    blocks = _build_logical_blocks(text, limit)

    chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    for block_text, is_protected in blocks:
        block_len = len(block_text)

        if block_len > limit:
            block_kind = "Protected" if is_protected else "Non-protected"
            logger.debug(
                (
                    "Oversized %s block encountered (%d > %d). "
                    "Keeping it atomic to preserve block boundaries."
                ),
                block_kind.lower(),
                block_len,
                limit,
            )
            logger.warning(
                (
                    "%s block (%d chars) exceeds limit (%d); "
                    "emitting oversized chunk to preserve block boundaries."
                ),
                block_kind,
                block_len,
                limit,
            )
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0
            chunks.append(block_text)
            continue

        if not current_parts:
            current_parts = [block_text]
            current_len = block_len
            continue

        if current_len + 2 + block_len <= limit:
            current_parts.append(block_text)
            current_len += 2 + block_len
            continue

        chunks.append("\n\n".join(current_parts))
        current_parts = [block_text]
        current_len = block_len

    if current_parts:
        chunks.append("\n\n".join(current_parts))
    return chunks if chunks else [""]


def _render_section(section: Section, body_override: Optional[str] = None) -> str:
    heading_prefix = _section_heading_prefix(section)
    body = body_override if body_override is not None else section.text

    if heading_prefix and body:
        return f"{heading_prefix}\n\n{body}"
    if heading_prefix:
        return heading_prefix
    return body


def _section_heading_prefix(section: Section) -> str:
    heading = section.heading.strip()
    if not heading:
        return ""
    level = max(1, min(section.level, 6))
    return f"{'#' * level} {heading}"


def split_sections_to_chunks(sections: List[Section], limit: int = DEFAULT_CHUNK_LIMIT) -> List[str]:
    if limit <= 0:
        raise ValueError("limit must be positive")

    normalized_sections: List[str] = []
    for section in sections:
        rendered = _render_section(section)
        if len(rendered) <= limit:
            normalized_sections.append(rendered)
            continue

        heading_prefix = _section_heading_prefix(section)
        overhead = len(heading_prefix) + 2 if heading_prefix else 0
        body_limit = limit - overhead
        if body_limit <= 0:
            raise ValueError("Heading is longer than chunk limit; increase --limit.")

        logger.debug(
            "Splitting section %r (rendered chars=%d) with body limit=%d.",
            section.heading,
            len(rendered),
            body_limit,
        )
        body_chunks = _split_text_with_protected_blocks(section.text, body_limit)
        for body_chunk in body_chunks:
            normalized_sections.append(_render_section(section, body_override=body_chunk))

    final_chunks: List[str] = []
    current = ""
    for section_text in normalized_sections:
        if not section_text:
            continue
        if not current:
            current = section_text
            continue
        if len(current) + 2 + len(section_text) <= limit:
            current = f"{current}\n\n{section_text}"
        else:
            final_chunks.append(current)
            current = section_text

    if current:
        final_chunks.append(current)
    return final_chunks


def write_markdown_chunks(chunks: List[str], output_dir: Union[str, Path], stem: str) -> List[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for idx, chunk in enumerate(chunks, start=1):
        # Width 3 keeps names compact; indices beyond 999 still serialize uniquely.
        file_path = output_path / f"{stem}_part_{idx:03d}.md"
        output = chunk
        if not output.endswith("\n"):
            output += "\n"
        file_path.write_text(output, encoding="utf-8")
        written.append(file_path)
    return written


def _resolve_output_dir(input_path: Path, output_dir: Optional[Union[str, Path]]) -> Path:
    return Path(output_dir) if output_dir else input_path.parent / f"{input_path.stem}_chunks"


def split_markdown_file_to_files(
    input_file: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    limit: int = DEFAULT_CHUNK_LIMIT,
) -> List[Path]:
    input_path = Path(input_file)
    sections = parse_markdown(input_path)
    chunks = split_sections_to_chunks(sections, limit=limit)
    target_dir = _resolve_output_dir(input_path, output_dir)
    return write_markdown_chunks(chunks, target_dir, input_path.stem)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Split a markdown file into chunked markdown files without splitting theorem/lemma/proof-style blocks."
        )
    )
    parser.add_argument("input_file", help="Path to input .md file")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_CHUNK_LIMIT,
        help=(
            "Maximum characters per output file. Oversized protected/fenced blocks "
            f"stay atomic and may exceed this limit (default: {DEFAULT_CHUNK_LIMIT})"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for output chunks (default: <input_stem>_chunks next to input)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned chunk sizes without writing output files",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    input_path = Path(args.input_file)
    try:
        sections = parse_markdown(input_path)
        chunks = split_sections_to_chunks(sections, limit=args.limit)
        target_dir = _resolve_output_dir(input_path, args.output_dir)

        if args.dry_run:
            print(f"Dry run: {len(chunks)} files would be written to {target_dir}")
            for idx, chunk in enumerate(chunks, start=1):
                path = target_dir / f"{input_path.stem}_part_{idx:03d}.md"
                written_len = len(chunk) if chunk.endswith("\n") else len(chunk) + 1
                print(f"{path} ({len(chunk)} chars raw, {written_len} chars written)")
            return 0

        written_files = write_markdown_chunks(chunks, target_dir, input_path.stem)
        print(f"Wrote {len(written_files)} files.")
        for path in written_files:
            print(path)
        return 0
    except FileNotFoundError:
        logger.error("File not found: %s", input_path)
    except ValueError as exc:
        logger.error("%s", exc)
    except Exception:
        logger.exception("Failed to split markdown")
    return 1


if __name__ == "__main__":
    sys.exit(main())
