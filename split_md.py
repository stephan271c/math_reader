import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Union


keywords = [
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
]


def get_robust_math_split_pattern() -> str:
    # Legacy theorem-style splitter (kept for compatibility).
    kw_str = "|".join(keywords)
    number_pattern = r"(?:[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*\.?)"
    pat_keyword_first = f"(?:{kw_str})(?:[\\.\\s]+{number_pattern})?"
    pat_number_first = f"(?:{number_pattern})[\\.\\s]+(?:{kw_str})"
    pat_keyword_only = f"(?:{kw_str})"
    return f"(?=\\n(?:#{{1,6}}\\s|\\*\\*|\\s)*(?:{pat_keyword_first}|{pat_number_first}|{pat_keyword_only}))"


def _split_text_smartly(text: str, pattern: str, limit: int = 30000) -> List[str]:
    # Legacy theorem-style splitting behavior.
    raw_chunks = re.split(pattern, text)
    final_chunks = []
    current_buffer = []
    current_len = 0

    for chunk in raw_chunks:
        if not chunk:
            continue
        chunk_len = len(chunk)

        if current_len > 0 and (current_len + chunk_len > limit):
            final_chunks.append("".join(current_buffer))
            current_buffer = [chunk]
            current_len = chunk_len
        else:
            current_buffer.append(chunk)
            current_len += chunk_len

    if current_buffer:
        final_chunks.append("".join(current_buffer))
    return final_chunks


def smart_split(
    input_data: Union[str, List[Dict[str, Union[str, int]]]], pattern: str, limit: int = 30000
) -> Union[List[str], List[Dict[str, Union[str, int]]]]:
    # Legacy theorem-style splitting behavior.
    if isinstance(input_data, str):
        return _split_text_smartly(input_data, pattern, limit)

    if not isinstance(input_data, list):
        raise ValueError("Input to smart_split must be a string or a list of dictionaries.")

    final_objects = []
    for obj in input_data:
        text = obj.get("text", "")
        if len(text) <= limit:
            final_objects.append(obj)
            continue

        chunks = _split_text_smartly(text, pattern, limit)
        if not chunks:
            final_objects.append(obj)
            continue

        final_objects.append({"heading": obj.get("heading", ""), "text": chunks[0]})
        for chunk in chunks[1:]:
            final_objects.append({"heading": "", "text": chunk})
    return final_objects


def parse_markdown(file_path: Union[str, Path]) -> List[Dict[str, Union[str, int]]]:
    objects: List[Dict[str, Union[str, int]]] = []
    current_heading: Optional[str] = None
    current_level = 1
    current_text_lines: List[str] = []
    heading_pattern = re.compile(r"^(#{1,6})\s+(.*)$")

    def process_chunk(heading: Optional[str], level: int, text_lines: List[str]) -> None:
        text_body = "\n".join(text_lines).strip()
        if not heading and not text_body:
            return
        objects.append(
            {
                "heading": heading.strip() if heading else "",
                "level": max(1, min(level, 6)),
                "text": text_body,
            }
        )

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.rstrip("\n")
                match = heading_pattern.match(line)
                if match:
                    process_chunk(current_heading, current_level, current_text_lines)
                    current_level = len(match.group(1))
                    current_heading = match.group(2).strip()
                    current_text_lines = []
                else:
                    current_text_lines.append(line)

            process_chunk(current_heading, current_level, current_text_lines)
    except FileNotFoundError:
        print(f"Error: File not found: {file_path}")
        return []

    return objects


def _split_long_block(text: str, limit: int) -> List[str]:
    text = text.strip()
    if not text:
        return [""]
    if len(text) <= limit:
        return [text]

    parts: List[str] = []
    current = ""
    for token in re.findall(r"\S+\s*", text):
        if len(token) > limit:
            if current.strip():
                parts.append(current.rstrip())
                current = ""
            start = 0
            while start < len(token):
                piece = token[start : start + limit].rstrip()
                if piece:
                    parts.append(piece)
                start += limit
            continue

        if len(current) + len(token) <= limit:
            current += token
        else:
            if current.strip():
                parts.append(current.rstrip())
            current = token.lstrip()

    if current.strip():
        parts.append(current.rstrip())
    return parts


def _split_text_by_paragraphs(text: str, limit: int) -> List[str]:
    text = text.strip()
    if not text:
        return [""]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    buffer: List[str] = []
    buffer_len = 0

    for paragraph in paragraphs:
        paragraph_parts = _split_long_block(paragraph, limit)
        for part in paragraph_parts:
            if not buffer:
                buffer = [part]
                buffer_len = len(part)
            elif buffer_len + 2 + len(part) <= limit:
                buffer.append(part)
                buffer_len += 2 + len(part)
            else:
                chunks.append("\n\n".join(buffer))
                buffer = [part]
                buffer_len = len(part)

    if buffer:
        chunks.append("\n\n".join(buffer))
    return chunks


def _render_section(section: Dict[str, Union[str, int]], body_override: Optional[str] = None) -> str:
    heading = str(section.get("heading", "")).strip()
    level = int(section.get("level", 1))
    body = (body_override if body_override is not None else str(section.get("text", ""))).strip()
    level = max(1, min(level, 6))

    if heading and body:
        return f"{'#' * level} {heading}\n\n{body}"
    if heading:
        return f"{'#' * level} {heading}"
    return body


def split_sections_to_chunks(
    sections: List[Dict[str, Union[str, int]]], limit: int = 30000
) -> List[str]:
    if limit <= 0:
        raise ValueError("limit must be positive")

    normalized_sections: List[str] = []
    for section in sections:
        rendered = _render_section(section)
        if len(rendered) <= limit:
            normalized_sections.append(rendered)
            continue

        heading = str(section.get("heading", "")).strip()
        level = int(section.get("level", 1))
        heading_prefix = f"{'#' * max(1, min(level, 6))} {heading}\n\n" if heading else ""
        body_limit = limit - len(heading_prefix)
        if body_limit <= 0:
            raise ValueError("Heading is longer than chunk limit; increase --limit.")

        body = str(section.get("text", ""))
        body_chunks = _split_text_by_paragraphs(body, body_limit)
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
        file_path = output_path / f"{stem}_part_{idx:03d}.md"
        file_path.write_text(chunk.rstrip() + "\n", encoding="utf-8")
        written.append(file_path)
    return written


def split_markdown_file_to_files(
    input_file: Union[str, Path], output_dir: Optional[Union[str, Path]] = None, limit: int = 30000
) -> List[Path]:
    input_path = Path(input_file)
    sections = parse_markdown(input_path)
    chunks = split_sections_to_chunks(sections, limit=limit)
    target_dir = Path(output_dir) if output_dir else input_path.parent / f"{input_path.stem}_chunks"
    return write_markdown_chunks(chunks, target_dir, input_path.stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split a markdown file into chunked markdown files by heading and paragraph boundaries."
    )
    parser.add_argument("input_file", help="Path to input .md file")
    parser.add_argument(
        "--limit",
        type=int,
        default=30000,
        help="Maximum characters per output file (default: 30000)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for output chunks (default: <input_stem>_chunks next to input)",
    )
    args = parser.parse_args()

    written_files = split_markdown_file_to_files(args.input_file, output_dir=args.output_dir, limit=args.limit)
    print(f"Wrote {len(written_files)} files.")
    for path in written_files:
        print(path)
