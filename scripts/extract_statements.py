#!/usr/bin/env python3
"""
Extract mathematical statements from arXiv LaTeX source files.

This script automatically:
1. Extracts tar.gz source files from arXiv papers
2. Finds .tex files within the extracted content
3. Parses mathematical statements (Definition, Theorem, Lemma, etc.)
4. Outputs structured JSON

Usage:
    python extract_statements.py --paper-id 2012.40007
    python extract_statements.py --all
"""

import argparse
import gzip
import json
import re
import shutil
import tarfile
from pathlib import Path


def detect_file_type(file_path: Path) -> str:
    """Detect the actual type of a file by reading its magic bytes."""
    with open(file_path, "rb") as f:
        header = f.read(16)
    
    # Check for PDF
    if header.startswith(b"%PDF"):
        return "pdf"
    
    # Check for gzip
    if header[:2] == b"\x1f\x8b":
        # It's gzip - but is it a tar inside or just a single file?
        try:
            with gzip.open(file_path, "rb") as gz:
                inner_header = gz.read(512)
                # Check for tar magic bytes at offset 257
                if len(inner_header) >= 262 and inner_header[257:262] == b"ustar":
                    return "tar.gz"
                # Check if it looks like a TeX file
                if b"\\document" in inner_header or b"\\begin" in inner_header or b"\\section" in inner_header:
                    return "gzipped_tex"
                # Default to gzipped single file
                return "gzipped_file"
        except Exception:
            return "unknown"
    
    return "unknown"


# Target statement environments and their possible names in LaTeX
STATEMENT_ENVIRONMENTS = {
    "definition": ["definition", "defn", "def"],
    "notation": ["notation", "notn"],
    "algorithm": ["algorithm", "alg", "algo"],
    "example": ["example", "ex"],
    "exercise": ["exercise"],
    "problem": ["problem", "prob"],
    "remark": ["remark", "rem"],
    "observation": ["observation", "obs"],
    "assumption": ["assumption"],
    "lemma": ["lemma", "lem"],
    "proposition": ["proposition", "prop"],
    "theorem": ["theorem", "thm"],
    "corollary": ["corollary", "cor"],
    "conjecture": ["conjecture", "conj"],
    "claim": ["claim"],
}

# Build a pattern to match any of the environment names
ALL_ENV_NAMES = []
for env_names in STATEMENT_ENVIRONMENTS.values():
    ALL_ENV_NAMES.extend(env_names)

# Create reverse mapping: environment name -> canonical type
ENV_TO_TYPE = {}
for canonical, variants in STATEMENT_ENVIRONMENTS.items():
    for variant in variants:
        ENV_TO_TYPE[variant] = canonical


PROOF_MARKERS = (
    re.compile(r"\\begin\{proof\*?\}", re.IGNORECASE),
    re.compile(r"\\proof\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*proof\.?(?=\s|$)", re.IGNORECASE),
)

END_COMMAND_TO_ENV = {
    "et": "theorem",
    "el": "lemma",
    "ep": "proposition",
    "ec": "corollary",
    "ed": "definition",
}


def _has_unescaped_percent(text: str) -> bool:
    """Return True when `text` contains an unescaped LaTeX comment marker (%)."""
    for idx, ch in enumerate(text):
        if ch != "%":
            continue
        backslashes = 0
        scan = idx - 1
        while scan >= 0 and text[scan] == "\\":
            backslashes += 1
            scan -= 1
        if backslashes % 2 == 0:
            return True
    return False


def is_position_commented(text: str, pos: int) -> bool:
    """Return True if character position is in a LaTeX line comment."""
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    return _has_unescaped_percent(prefix)


def normalize_shorthand_env_endings(tex_content: str) -> str:
    """Expand shorthand commands (e.g. \\et) into explicit \\end{...} markers."""
    normalized = tex_content
    for command, env_name in END_COMMAND_TO_ENV.items():
        pattern = re.compile(rf"\\{re.escape(command)}\b")
        replacements: list[tuple[int, int, str]] = []
        for match in pattern.finditer(normalized):
            if is_position_commented(normalized, match.start()):
                continue
            replacements.append((match.start(), match.end(), rf"\end{{{env_name}}}"))

        if not replacements:
            continue

        parts: list[str] = []
        cursor = 0
        for start, end, replacement in replacements:
            parts.append(normalized[cursor:start])
            parts.append(replacement)
            cursor = end
        parts.append(normalized[cursor:])
        normalized = "".join(parts)

    return normalized


def find_first_proof_marker(text: str, start: int = 0, end: int | None = None) -> int | None:
    """Find earliest uncommented proof marker position."""
    end_pos = len(text) if end is None else end
    first_pos: int | None = None
    for marker in PROOF_MARKERS:
        for match in marker.finditer(text, start, end_pos):
            pos = match.start()
            if is_position_commented(text, pos):
                continue
            if first_pos is None or pos < first_pos:
                first_pos = pos
    return first_pos


def split_statement_and_proof(text: str) -> tuple[str, str | None]:
    """Split statement body and inline proof text if an explicit marker exists."""
    cut = find_first_proof_marker(text)
    if cut is None:
        return text.strip(), None

    statement = text[:cut].strip()
    proof = text[cut:].strip()
    if not statement or not proof:
        return text.strip(), None
    return statement, proof


def _only_whitespace_or_comments(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("%"):
            continue
        return False
    return True


def extract_trailing_proof(segment: str) -> str | None:
    """Extract proof from trailing segment if proof starts immediately after comments/whitespace."""
    cut = find_first_proof_marker(segment)
    if cut is None:
        return None
    if not _only_whitespace_or_comments(segment[:cut]):
        return None
    proof = segment[cut:].strip()
    return proof or None


def get_paper_directory(paper_id: str, data_dir: Path) -> Path | None:
    """Find the directory for a paper given its ID."""
    # Papers are organized in buckets of 100
    for bucket_dir in data_dir.iterdir():
        if bucket_dir.is_dir():
            paper_dir = bucket_dir / paper_id
            if paper_dir.exists():
                return paper_dir
    return None


def extract_source(paper_dir: Path, paper_id: str) -> Path | None:
    """Extract the source file, handling different arXiv source formats.
    
    arXiv sources can be:
    1. tar.gz archives (multi-file submissions)
    2. gzipped single .tex files
    3. PDF files (no LaTeX source available)
    """
    source_file = paper_dir / f"{paper_id}_source.tar.gz"
    source_dir = paper_dir / f"{paper_id}_source"
    
    if not source_file.exists():
        print(f"  No source file found: {source_file}")
        return None
    
    if source_dir.exists() and any(source_dir.iterdir()):
        # Already extracted
        return source_dir
    
    # Detect the actual file type
    file_type = detect_file_type(source_file)
    
    source_dir.mkdir(exist_ok=True)
    
    if file_type == "pdf":
        print(f"  Skipping PDF-only submission: {source_file.name}")
        source_dir.rmdir()  # Clean up empty directory
        return None
    
    elif file_type == "tar.gz":
        # Standard tar.gz archive
        try:
            with tarfile.open(source_file, "r:gz") as tar:
                tar.extractall(source_dir, filter="data")
            print(f"  Extracted tar.gz: {source_file.name}")
        except tarfile.TarError as e:
            print(f"  Error extracting tar.gz {source_file}: {e}")
            return None
    
    elif file_type in ("gzipped_tex", "gzipped_file"):
        # Single gzipped file (usually a .tex file)
        try:
            with gzip.open(source_file, "rb") as gz:
                content = gz.read()
            
            # Try to determine the original filename from gzip header
            # or default to paper_id.tex
            output_name = f"{paper_id}.tex"
            output_path = source_dir / output_name
            output_path.write_bytes(content)
            print(f"  Decompressed gzipped file: {source_file.name} -> {output_name}")
        except Exception as e:
            print(f"  Error decompressing {source_file}: {e}")
            return None
    
    else:
        print(f"  Unknown source format: {source_file.name} (type: {file_type})")
        source_dir.rmdir()  # Clean up empty directory
        return None
    
    return source_dir


def find_tex_files(source_dir: Path) -> list[Path]:
    """Recursively find all .tex files in the source directory."""
    return list(source_dir.rglob("*.tex"))


def parse_statements(tex_content: str, tex_file: Path) -> list[dict]:
    """Parse all mathematical statements from LaTeX content."""
    statements = []
    normalized_content = normalize_shorthand_env_endings(tex_content)
    
    # Build regex pattern for all environment names
    # Pattern: \begin{env_name}[optional_label]...\end{env_name}
    env_pattern = "|".join(re.escape(name) for name in ALL_ENV_NAMES)
    
    # Match \begin{env}[label] or \begin{env} followed by content until \end{env}
    pattern = re.compile(
        r"\\begin\{(" + env_pattern + r")(\*?)\}"
        r"(?:\[([^\]]*)\])?"  # Optional label in brackets
        r"(?:\\label\{([^}]*)\})?"  # Optional \label{...}
        r"(.*?)"  # Content (non-greedy)
        r"\\end\{\1\2\}",  # Matching \end{env}, preserving optional star
        re.DOTALL | re.IGNORECASE
    )
    
    # Track line numbers
    lines = normalized_content.split('\n')
    cumulative_pos = 0
    line_positions = []
    for i, line in enumerate(lines, 1):
        line_positions.append(cumulative_pos)
        cumulative_pos += len(line) + 1  # +1 for newline
    
    def get_line_number(pos: int) -> int:
        """Get line number from character position."""
        for i, line_pos in enumerate(line_positions):
            if line_pos > pos:
                return i
        return len(lines)
    
    def is_commented_out(content: str) -> bool:
        """Check if content is entirely commented out."""
        content = content.strip()
        if not content:
            return True
        # Check if all non-empty lines start with %
        non_empty_lines = [line for line in content.split('\n') if line.strip()]
        if not non_empty_lines:
            return True
        return all(line.strip().startswith('%') for line in non_empty_lines)
    
    matches = list(pattern.finditer(normalized_content))

    for idx, match in enumerate(matches):
        env_name = match.group(1).lower()
        bracket_label = match.group(3)  # Label in [brackets]
        latex_label = match.group(4)    # \label{...}
        content = match.group(5).strip()
        
        # Skip if the \begin{...} line itself is commented
        if is_position_commented(normalized_content, match.start()):
            continue
        
        # Skip commented-out statements (content is all comments)
        if is_commented_out(content):
            continue
        
        # Use the canonical type
        statement_type = ENV_TO_TYPE.get(env_name, env_name)
        
        # Prefer \label{} over [bracket] label
        label = latex_label or bracket_label
        
        # Get line number
        line_num = get_line_number(match.start())

        statement_text, proof_text = split_statement_and_proof(content)
        if proof_text is None:
            next_start = (
                matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized_content)
            )
            trailing_segment = normalized_content[match.end():next_start]
            proof_text = extract_trailing_proof(trailing_segment)
        
        statements.append({
            "type": statement_type,
            "label": label,
            "statement": statement_text,
            "proof": proof_text,
            "source_file": tex_file.name,
            "line_number": line_num
        })
    
    return statements


def process_paper(paper_id: str, data_dir: Path, cleanup: bool = False) -> dict | None:
    """Process a single paper and extract statements."""
    print(f"Processing paper: {paper_id}")
    
    paper_dir = get_paper_directory(paper_id, data_dir)
    if not paper_dir:
        print(f"  Paper directory not found: {paper_id}")
        return None
    
    source_dir = extract_source(paper_dir, paper_id)
    if not source_dir:
        return None
    
    tex_files = find_tex_files(source_dir)
    if not tex_files:
        print(f"  No .tex files found in {source_dir}")
        return None
    
    print(f"  Found {len(tex_files)} .tex file(s)")
    
    all_statements = []
    source_file_names = []
    
    for tex_file in tex_files:
        try:
            content = tex_file.read_text(encoding="utf-8", errors="replace")
            statements = parse_statements(content, tex_file)
            all_statements.extend(statements)
            source_file_names.append(tex_file.name)
            print(f"    {tex_file.name}: {len(statements)} statements")
        except Exception as e:
            print(f"    Error reading {tex_file}: {e}")
    
    # Deduplicate across different source files only.
    # Some archives contain multiple copies of the same paper (e.g. a draft
    # and a manuscript).  Intra-file restatements (appendix lemmas) are kept.
    if len(source_file_names) > 1:
        seen: dict[tuple[str, str], str] = {}  # (type, statement) -> source_file
        unique: list[dict] = []
        cross_file_dupes = 0
        for stmt in all_statements:
            key = (stmt["type"], stmt["statement"])
            prev_file = seen.get(key)
            if prev_file is not None and prev_file != stmt["source_file"]:
                cross_file_dupes += 1
                continue
            if prev_file is None:
                seen[key] = stmt["source_file"]
            unique.append(stmt)
        if cross_file_dupes:
            print(f"  Removed {cross_file_dupes} cross-file duplicate statement(s)")
        all_statements = unique
    
    result = {
        "paper_id": paper_id,
        "source_files": source_file_names,
        "statements": all_statements
    }
    
    # Save to JSON
    output_file = paper_dir / "statements.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_file}")
    
    # Optional cleanup: delete extracted directory and source tar file
    if cleanup:
        source_file = paper_dir / f"{paper_id}_source.tar.gz"
        if source_dir.exists():
            shutil.rmtree(source_dir)
            print(f"  Deleted extracted directory: {source_dir.name}")
        if source_file.exists():
            source_file.unlink()
            print(f"  Deleted source file: {source_file.name}")
    
    return result


def process_all_papers(
    data_dir: Path, subdir: str | None = None, cleanup: bool = False
) -> list[dict]:
    """Process all papers in the data directory."""
    results = []
    
    # If a specific subdirectory is requested, only process that one
    if subdir:
        bucket_dir = data_dir / subdir
        if not bucket_dir.exists() or not bucket_dir.is_dir():
            print(f"Error: Subdirectory not found: {subdir}")
            return []
        
        dirs_to_process = [bucket_dir]
    else:
        # Process all subdirectories
        dirs_to_process = sorted([d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])

    for bucket_dir in dirs_to_process:
        print(f"Processing directory: {bucket_dir.name}")
        for paper_dir in sorted(bucket_dir.iterdir()):
            if not paper_dir.is_dir():
                continue
            
            paper_id = paper_dir.name
            result = process_paper(paper_id, data_dir, cleanup=cleanup)
            if result:
                results.append(result)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract mathematical statements from arXiv LaTeX source files"
    )
    parser.add_argument(
        "--paper-id",
        help="Process a specific paper ID (e.g., 2012.40007)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all papers in the data directory"
    )
    parser.add_argument(
        "--subdir",
        help="Process a specific subdirectory (e.g., '101-200')"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Path to the data directory (default: ./data)"
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete extracted source directory and source archive after processing",
    )
    
    args = parser.parse_args()
    
    if not args.data_dir.exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        return 1
    
    if args.paper_id:
        result = process_paper(args.paper_id, args.data_dir, cleanup=args.cleanup)
        if result:
            print(f"\nExtracted {len(result['statements'])} statements")
        return 0 if result else 1
    elif args.subdir:
        results = process_all_papers(
            args.data_dir, subdir=args.subdir, cleanup=args.cleanup
        )
        total_statements = sum(len(r["statements"]) for r in results)
        print(f"\nProcessed {len(results)} papers, extracted {total_statements} statements")
        return 0
    elif args.all:
        results = process_all_papers(args.data_dir, cleanup=args.cleanup)
        total_statements = sum(len(r["statements"]) for r in results)
        print(f"\nProcessed {len(results)} papers, extracted {total_statements} statements")
        return 0
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    exit(main())
