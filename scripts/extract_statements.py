#!/usr/bin/env python3
"""
Extract mathematical statements and link references from arXiv LaTeX source files.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from scripts.reference_extraction import (
    find_absolute_references,
    normalize_reference_label,
    normalize_type,
    parse_bracket_citation_items,
    parse_equation_labels,
)


def detect_file_type(file_path: Path) -> str:
    """Detect the actual type of a file by reading its magic bytes."""
    with open(file_path, "rb") as f:
        header = f.read(16)

    if header.startswith(b"%PDF"):
        return "pdf"

    if header[:2] == b"\x1f\x8b":
        try:
            with gzip.open(file_path, "rb") as gz:
                inner_header = gz.read(512)
                if len(inner_header) >= 262 and inner_header[257:262] == b"ustar":
                    return "tar.gz"
                if b"\\document" in inner_header or b"\\begin" in inner_header or b"\\section" in inner_header:
                    return "gzipped_tex"
                return "gzipped_file"
        except Exception:
            return "unknown"

    return "unknown"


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

ALL_ENV_NAMES: list[str] = []
for env_names in STATEMENT_ENVIRONMENTS.values():
    ALL_ENV_NAMES.extend(env_names)

ENV_TO_TYPE: dict[str, str] = {}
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

EQUATION_ENV_PATTERN = re.compile(
    r"\\begin\{(?P<env>equation|align|gather|multline|eqnarray|displaymath)(?P<star>\*?)\}"
    r"(?P<body>.*?)"
    r"\\end\{(?P=env)(?P=star)\}",
    re.DOTALL | re.IGNORECASE,
)

TAG_RE = re.compile(r"\\tag\*?\{([^}]*)\}")
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
NEWLABEL_RE = re.compile(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}")
BIBCITE_RE = re.compile(r"\\bibcite\{([^}]*)\}\{([^}]*)\}")

REF_COMMAND_RE = re.compile(r"\\(?P<cmd>eqref|ref|cref|Cref|autoref|vref|Vref)\{(?P<labels>[^}]+)\}")
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]+)\}"
)
EQUATION_MENTION_RE = re.compile(
    r"(?:Eq(?:uation)?\.?\s*)?\(\s*[A-Za-z]?\d+(?:\.\d+)+(?:\s*\)\s*\(\s*[a-zivxlcdm]+\s*)?\)",
    re.IGNORECASE,
)
BIBITEM_RE = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}")
NEWTHEOREM_RE = re.compile(
    r"\\newtheorem\*?\{(?P<env>[^}]+)\}"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<title>[^}]*)\}"
    r"(?:\[[^\]]+\])?",
    re.IGNORECASE,
)

STATEMENT_DELIMITER_RE = re.compile(
    r"\\(?:begin|end)\{(?:"
    + "|".join(re.escape(name) for name in ALL_ENV_NAMES)
    + r"|proof\*?)\}",
    re.IGNORECASE,
)

FIGURE_CONTEXT_RE = re.compile(r"\\begin\{figure\*?\}|\\caption\{|\\includegraphics", re.IGNORECASE)
TABLE_CONTEXT_RE = re.compile(r"\\begin\{table\*?\}", re.IGNORECASE)
SECTION_CONTEXT_RE = re.compile(r"\\(?:sub)*section\*?\{|\\chapter\*?\{|\\part\*?\{|\\paragraph\*?\{", re.IGNORECASE)
ITEM_CONTEXT_RE = re.compile(r"\\item\b|\\begin\{(?:itemize|enumerate|description)\}", re.IGNORECASE)

NON_MATH_LABEL_PREFIXES: dict[str, tuple[str, ...]] = {
    "figure": ("fig", "figure", "img", "image", "plot"),
    "table": ("tab", "table", "tbl"),
    "section": ("sec", "section", "subsec", "subsection", "chap", "chapter", "app", "appendix"),
    "item": ("item", "itm", "enum"),
}

NON_MATH_REASON_PRIORITY = {
    "figure": 0,
    "table": 1,
    "section": 2,
    "item": 3,
}


@dataclass(frozen=True)
class ReferencePolicy:
    profile: Literal["gold", "legacy"] = "gold"
    enable_bracket_citations: bool = False
    textual_absolute_mode: Literal["guarded", "legacy", "off"] = "guarded"
    reference_scope: Literal["math", "all"] = "math"


def build_reference_policy(
    profile: str,
    *,
    enable_bracket_citations: bool,
    textual_absolute_mode: str | None,
    reference_scope: str | None = None,
) -> ReferencePolicy:
    if profile == "legacy":
        effective_brackets = True
        effective_textual_mode: Literal["guarded", "legacy", "off"] = "legacy"
    else:
        effective_brackets = False
        effective_textual_mode = "guarded"

    if profile == "gold" and enable_bracket_citations:
        effective_brackets = True

    if textual_absolute_mode is not None:
        if textual_absolute_mode not in {"guarded", "legacy", "off"}:
            raise ValueError(f"Unsupported textual absolute mode: {textual_absolute_mode}")
        effective_textual_mode = textual_absolute_mode

    effective_reference_scope: Literal["math", "all"] = "math"
    if reference_scope is not None:
        if reference_scope not in {"math", "all"}:
            raise ValueError(f"Unsupported reference scope: {reference_scope}")
        effective_reference_scope = "all" if reference_scope == "all" else "math"

    return ReferencePolicy(
        profile="legacy" if profile == "legacy" else "gold",
        enable_bracket_citations=effective_brackets,
        textual_absolute_mode=effective_textual_mode,
        reference_scope=effective_reference_scope,
    )


def _has_unescaped_percent(text: str) -> bool:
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
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    return _has_unescaped_percent(prefix)


def normalize_shorthand_env_endings(tex_content: str) -> str:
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
    cut = find_first_proof_marker(text)
    if cut is None:
        return text.strip(), None

    statement = text[:cut].strip()
    proof = text[cut:].strip()
    if not statement or not proof:
        return text.strip(), None
    return statement, proof


def split_statement_and_proof_with_offset(text: str) -> tuple[str, str | None, int | None]:
    cut = find_first_proof_marker(text)
    if cut is None:
        return text.strip(), None, None

    statement = text[:cut].strip()
    proof = text[cut:].strip()
    if not statement or not proof:
        return text.strip(), None, None
    return statement, proof, cut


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
    cut = find_first_proof_marker(segment)
    if cut is None:
        return None
    if not _only_whitespace_or_comments(segment[:cut]):
        return None
    proof = segment[cut:].strip()
    return proof or None


def extract_trailing_proof_with_offset(segment: str) -> tuple[str | None, int | None]:
    cut = find_first_proof_marker(segment)
    if cut is None:
        return None, None
    if not _only_whitespace_or_comments(segment[:cut]):
        return None, None
    proof = segment[cut:].strip()
    return (proof or None), cut


def _line_positions(text: str) -> tuple[list[str], list[int]]:
    lines = text.split("\n")
    positions: list[int] = []
    cumulative = 0
    for line in lines:
        positions.append(cumulative)
        cumulative += len(line) + 1
    return lines, positions


def _line_number_from_pos(line_positions: list[int], pos: int) -> int:
    for i, line_pos in enumerate(line_positions):
        if line_pos > pos:
            return i
    return len(line_positions)


def _span_overlaps(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    for s_start, s_end in spans:
        if start < s_end and s_start < end:
            return True
    return False


def _sanitize_line_context(line: str | None) -> str:
    if line is None:
        return ""
    return line.strip()


def _line_has_statement_delimiter(line: str) -> bool:
    if not line.strip():
        return False
    if STATEMENT_DELIMITER_RE.search(line):
        return True
    return any(marker.search(line) for marker in PROOF_MARKERS)


def _extract_line_context(lines: list[str], line_number: int) -> dict[str, str]:
    idx = line_number - 1
    prev_line = lines[idx - 1] if idx - 1 >= 0 else None
    curr_line = lines[idx] if 0 <= idx < len(lines) else ""
    next_line = lines[idx + 1] if idx + 1 < len(lines) else None

    if prev_line is not None and _line_has_statement_delimiter(prev_line):
        prev_line = ""
    if next_line is not None and _line_has_statement_delimiter(next_line):
        next_line = ""

    return {
        "prev": _sanitize_line_context(prev_line),
        "line": _sanitize_line_context(curr_line),
        "next": _sanitize_line_context(next_line),
    }


def discover_statement_environments(tex_contents: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    env_names = list(ALL_ENV_NAMES)
    env_to_type = dict(ENV_TO_TYPE)
    seen = set(env_names)

    for content in tex_contents.values():
        for match in NEWTHEOREM_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            raw_env = match.group("env").strip().lower()
            if not raw_env:
                continue
            title = match.group("title").strip()
            mapped_type = normalize_type(title) or raw_env

            env_to_type[raw_env] = mapped_type
            if raw_env not in seen:
                env_names.append(raw_env)
                seen.add(raw_env)

    return env_names, env_to_type


def parse_statements(
    tex_content: str,
    tex_file: Path,
    *,
    normalized_content: str | None = None,
    statement_env_names: list[str] | None = None,
    statement_env_to_type: dict[str, str] | None = None,
) -> list[dict]:
    """Parse all mathematical statements from LaTeX content."""
    statements: list[dict[str, Any]] = []
    normalized = normalized_content if normalized_content is not None else normalize_shorthand_env_endings(tex_content)

    active_env_names = statement_env_names if statement_env_names is not None else ALL_ENV_NAMES
    active_env_to_type = statement_env_to_type if statement_env_to_type is not None else ENV_TO_TYPE
    env_pattern = "|".join(re.escape(name) for name in active_env_names)
    pattern = re.compile(
        r"\\begin\{(" + env_pattern + r")(\*?)\}"
        r"(?:\s*\[[^\]]*\])?"
        r"(.*?)"
        r"\\end\{\1\2\}",
        re.DOTALL | re.IGNORECASE,
    )

    lines, line_positions = _line_positions(normalized)

    def get_line_number(pos: int) -> int:
        return _line_number_from_pos(line_positions, pos)

    def is_commented_out(content: str) -> bool:
        stripped = content.strip()
        if not stripped:
            return True
        non_empty_lines = [line for line in stripped.split("\n") if line.strip()]
        if not non_empty_lines:
            return True
        return all(line.strip().startswith("%") for line in non_empty_lines)

    matches = list(pattern.finditer(normalized))
    for idx, match in enumerate(matches):
        env_name = match.group(1).lower()
        content_raw = match.group(3)
        content = content_raw.strip()

        if is_position_commented(normalized, match.start()):
            continue
        if is_commented_out(content):
            continue

        statement_type = active_env_to_type.get(env_name, env_name)

        line_num = get_line_number(match.start())
        line_end = get_line_number(match.end())

        statement_text, proof_text, inline_proof_offset = split_statement_and_proof_with_offset(content)
        statement_labels = [
            label
            for raw_label in LABEL_RE.findall(statement_text)
            if (label := normalize_reference_label(raw_label)) is not None
        ]
        label = statement_labels[0] if statement_labels else None

        all_labels: list[str] = []
        for raw_label in LABEL_RE.findall(content):
            normalized_label = normalize_reference_label(raw_label)
            if normalized_label and normalized_label not in all_labels:
                all_labels.append(normalized_label)

        trailing_proof_span: tuple[int, int] | None = None
        if proof_text is None:
            next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized)
            trailing_segment = normalized[match.end() : next_start]
            trailing_proof, trailing_cut = extract_trailing_proof_with_offset(trailing_segment)
            if trailing_proof is not None and trailing_cut is not None:
                proof_text = trailing_proof
                proof_abs_start = match.end() + trailing_cut
                trailing_proof_span = (proof_abs_start, proof_abs_start + len(trailing_proof))

        proof_span: tuple[int, int] | None = None
        if inline_proof_offset is not None and proof_text is not None:
            proof_abs_start = match.start(3) + inline_proof_offset
            proof_span = (proof_abs_start, proof_abs_start + len(proof_text))
        elif trailing_proof_span is not None:
            proof_span = trailing_proof_span

        statements.append(
            {
                "type": statement_type,
                "label": label,
                "statement": statement_text,
                "proof": proof_text,
                "source_file": tex_file.name,
                "line_number": line_num,
                "_statement_span": (match.start(), match.end()),
                "_statement_line_span": (line_num, line_end),
                "_proof_span": proof_span,
                "_all_labels": all_labels,
                "_source_file_path": str(tex_file),
            }
        )

    return statements


def get_paper_directory(paper_id: str, data_dir: Path) -> Path | None:
    for bucket_dir in data_dir.iterdir():
        if bucket_dir.is_dir():
            paper_dir = bucket_dir / paper_id
            if paper_dir.exists():
                return paper_dir
    return None


def extract_source(paper_dir: Path, paper_id: str) -> Path | None:
    source_file = paper_dir / f"{paper_id}_source.tar.gz"
    source_dir = paper_dir / f"{paper_id}_source"

    if not source_file.exists():
        print(f"  No source file found: {source_file}")
        return None

    if source_dir.exists() and any(source_dir.iterdir()):
        return source_dir

    file_type = detect_file_type(source_file)

    source_dir.mkdir(exist_ok=True)

    if file_type == "pdf":
        print(f"  Skipping PDF-only submission: {source_file.name}")
        source_dir.rmdir()
        return None

    if file_type == "tar.gz":
        try:
            with tarfile.open(source_file, "r:gz") as tar:
                tar.extractall(source_dir, filter="data")
            print(f"  Extracted tar.gz: {source_file.name}")
        except tarfile.TarError as exc:
            print(f"  Error extracting tar.gz {source_file}: {exc}")
            return None
        return source_dir

    if file_type in ("gzipped_tex", "gzipped_file"):
        try:
            with gzip.open(source_file, "rb") as gz:
                content = gz.read()
            output_name = f"{paper_id}.tex"
            output_path = source_dir / output_name
            output_path.write_bytes(content)
            print(f"  Decompressed gzipped file: {source_file.name} -> {output_name}")
        except Exception as exc:
            print(f"  Error decompressing {source_file}: {exc}")
            return None
        return source_dir

    print(f"  Unknown source format: {source_file.name} (type: {file_type})")
    source_dir.rmdir()
    return None


def find_tex_files(source_dir: Path) -> list[Path]:
    return list(source_dir.rglob("*.tex"))


def _parse_aux_files(work_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    label_to_number: dict[str, str] = {}
    bib_key_to_marker: dict[str, str] = {}

    for aux_file in work_dir.rglob("*.aux"):
        try:
            text = aux_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for match in NEWLABEL_RE.finditer(text):
            label = normalize_reference_label(match.group(1))
            number = normalize_reference_label(match.group(2))
            if label and number and label not in label_to_number:
                label_to_number[label] = number

        for match in BIBCITE_RE.finditer(text):
            key = match.group(1).strip()
            marker = match.group(2).strip()
            if key and marker and key not in bib_key_to_marker:
                bib_key_to_marker[key] = marker

    return label_to_number, bib_key_to_marker


def _find_compile_targets(tex_files: list[Path]) -> list[Path]:
    ranked: list[tuple[int, Path]] = []
    for tex_file in tex_files:
        try:
            text = tex_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        has_documentclass = bool(re.search(r"\\documentclass", text))
        score = 0
        if has_documentclass:
            score += 10
        if tex_file.name.lower() in {"main.tex", "paper.tex"}:
            score += 5
        ranked.append((score, tex_file))

    ranked.sort(key=lambda item: (-item[0], len(item[1].parts), str(item[1])))
    return [item[1] for item in ranked]


def compile_aux_mappings(
    source_dir: Path,
    tex_files: list[Path],
) -> tuple[dict[str, str], dict[str, str], bool, dict[str, Any]]:
    """Best-effort .aux extraction in /tmp; never fails the pipeline."""
    compile_info: dict[str, Any] = {
        "available": False,
        "engine": None,
        "attempts": 0,
        "had_errors": False,
    }
    if not tex_files:
        return {}, {}, False, compile_info

    compile_targets = _find_compile_targets(tex_files)
    if not compile_targets:
        return {}, {}, False, compile_info

    tmp_root = Path(tempfile.mkdtemp(prefix="extract_aux_", dir="/tmp"))
    work_dir = tmp_root / "source"
    shutil.copytree(source_dir, work_dir)

    engines = ("pdflatex", "lualatex")
    try:
        for target in compile_targets[:3]:
            rel_target = target.relative_to(source_dir)
            target_in_tmp = work_dir / rel_target
            if not target_in_tmp.exists():
                continue
            for engine in engines:
                compile_info["attempts"] = int(compile_info["attempts"]) + 1
                try:
                    run = subprocess.run(
                        [engine, "-interaction=nonstopmode", "-file-line-error", "-draftmode", str(target_in_tmp.name)],
                        cwd=target_in_tmp.parent,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=45,
                        check=False,
                    )
                    if run.returncode != 0:
                        compile_info["had_errors"] = True
                except (OSError, subprocess.TimeoutExpired):
                    compile_info["had_errors"] = True
                    continue

                labels, bib_map = _parse_aux_files(work_dir)
                if labels or bib_map:
                    compile_info["available"] = True
                    compile_info["engine"] = engine
                    return labels, bib_map, True, compile_info

        labels, bib_map = _parse_aux_files(work_dir)
        compile_info["available"] = bool(labels or bib_map)
        return labels, bib_map, bool(compile_info["available"]), compile_info
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _collect_blocked_spans(statements: list[dict[str, Any]]) -> dict[str, list[tuple[int, int]]]:
    blocked: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for stmt in statements:
        source_file = stmt.get("source_file")
        if not isinstance(source_file, str):
            continue
        span = stmt.get("_statement_span")
        if isinstance(span, tuple) and len(span) == 2:
            blocked[source_file].append((int(span[0]), int(span[1])))
        proof_span = stmt.get("_proof_span")
        if isinstance(proof_span, tuple) and len(proof_span) == 2:
            blocked[source_file].append((int(proof_span[0]), int(proof_span[1])))

    for spans in blocked.values():
        spans.sort(key=lambda item: (item[0], item[1]))
    return blocked


def extract_equation_candidates(
    tex_content: str,
    source_file: str,
    blocked_spans: list[tuple[int, int]],
    aux_label_to_number: dict[str, str],
) -> list[dict[str, Any]]:
    lines, line_positions = _line_positions(tex_content)

    def line_number(pos: int) -> int:
        return _line_number_from_pos(line_positions, pos)

    candidates: list[dict[str, Any]] = []
    for match in EQUATION_ENV_PATTERN.finditer(tex_content):
        start, end = match.start(), match.end()
        if is_position_commented(tex_content, start):
            continue
        if _span_overlaps(blocked_spans, start, end):
            continue

        body = match.group("body")
        labels: list[str] = []
        for raw_label in LABEL_RE.findall(body):
            normalized = normalize_reference_label(raw_label)
            if normalized and normalized not in labels:
                labels.append(normalized)

        display_numbers: list[str] = []
        for raw_tag in TAG_RE.findall(body):
            normalized = normalize_reference_label(raw_tag)
            if normalized and normalized not in display_numbers:
                display_numbers.append(normalized)

        for label in labels:
            mapped = normalize_reference_label(aux_label_to_number.get(label))
            if mapped and mapped not in display_numbers:
                display_numbers.append(mapped)

        if not display_numbers:
            for eq_label in parse_equation_labels(body):
                if eq_label not in display_numbers:
                    display_numbers.append(eq_label)

        if not labels and not display_numbers:
            continue

        stmt_line = line_number(start)
        line_context = _extract_line_context(lines, stmt_line)

        candidates.append(
            {
                "source_file": source_file,
                "char_start": start,
                "char_end": end,
                "line_number": stmt_line,
                "display_numbers": display_numbers,
                "latex_labels": labels,
                "content_excerpt": body.strip()[:220],
                "line_context": line_context,
            }
        )

    return candidates


def _parse_bibitems_from_text(text: str, source_file: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    matches = list(BIBITEM_RE.finditer(text))
    for idx, match in enumerate(matches):
        key = match.group(1).strip()
        if not key:
            continue
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        entry_text = text[start:end].strip()
        items.append(
            {
                "bib_key": key,
                "entry_text": entry_text,
                "source_file": source_file,
            }
        )
    return items


def extract_bibliography_registry(
    source_dir: Path,
    tex_contents: dict[str, str],
    aux_bib_key_to_marker: dict[str, str],
) -> dict[str, dict[str, str]]:
    registry: dict[str, dict[str, str]] = {}

    for source_file, content in tex_contents.items():
        for item in _parse_bibitems_from_text(content, source_file):
            key = item["bib_key"]
            if key not in registry:
                entry = dict(item)
                marker = aux_bib_key_to_marker.get(key)
                if marker:
                    entry["citation_marker"] = marker
                registry[key] = entry

    for bbl_file in source_dir.rglob("*.bbl"):
        try:
            text = bbl_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for item in _parse_bibitems_from_text(text, bbl_file.name):
            key = item["bib_key"]
            if key not in registry:
                entry = dict(item)
                marker = aux_bib_key_to_marker.get(key)
                if marker:
                    entry["citation_marker"] = marker
                registry[key] = entry

    return registry


def _non_math_reason_from_context(label: str, context: str) -> str | None:
    if FIGURE_CONTEXT_RE.search(context):
        return "figure"
    if TABLE_CONTEXT_RE.search(context):
        return "table"
    if SECTION_CONTEXT_RE.search(context):
        return "section"
    if ITEM_CONTEXT_RE.search(context):
        return "item"

    compact = label.lower()
    for reason, prefixes in NON_MATH_LABEL_PREFIXES.items():
        if any(compact.startswith(prefix) for prefix in prefixes):
            return reason
    return None


def collect_non_math_label_scopes(tex_contents: dict[str, str]) -> dict[str, str]:
    scopes: dict[str, str] = {}
    for content in tex_contents.values():
        for match in LABEL_RE.finditer(content):
            normalized_label = normalize_reference_label(match.group(1))
            if not normalized_label:
                continue
            window_start = max(0, match.start() - 220)
            window_end = min(len(content), match.end() + 220)
            context = content[window_start:window_end]
            reason = _non_math_reason_from_context(normalized_label, context)
            if not reason:
                continue

            current = scopes.get(normalized_label)
            if current is None:
                scopes[normalized_label] = reason
                continue

            if NON_MATH_REASON_PRIORITY[reason] < NON_MATH_REASON_PRIORITY[current]:
                scopes[normalized_label] = reason

    return scopes


def collect_non_math_label_objects(tex_contents: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    objects: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int, str]] = set()

    for source_file, content in tex_contents.items():
        lines, line_positions = _line_positions(content)
        for match in LABEL_RE.finditer(content):
            normalized_label = normalize_reference_label(match.group(1))
            if not normalized_label:
                continue

            window_start = max(0, match.start() - 220)
            window_end = min(len(content), match.end() + 220)
            context = content[window_start:window_end]
            reason = _non_math_reason_from_context(normalized_label, context)
            if not reason:
                continue

            line_number = _line_number_from_pos(line_positions, match.start())
            key = (normalized_label, source_file, line_number, reason)
            if key in seen:
                continue
            seen.add(key)

            objects[normalized_label].append(
                {
                    "object_type": reason,
                    "latex_label": normalized_label,
                    "source_file": source_file,
                    "line_number": line_number,
                    "line_context": _extract_line_context(lines, line_number),
                    "content_excerpt": context.strip()[:220],
                }
            )

    return objects


def _extract_statement_equation_numbers(
    statement: dict[str, Any],
    aux_label_to_number: dict[str, str],
) -> list[str]:
    text_parts = [statement.get("statement") or "", statement.get("proof") or ""]
    text = "\n".join(part for part in text_parts if part)

    numbers: list[str] = []
    for raw_tag in TAG_RE.findall(text):
        normalized = normalize_reference_label(raw_tag)
        if normalized and normalized not in numbers:
            numbers.append(normalized)

    for raw_label in LABEL_RE.findall(text):
        normalized_label = normalize_reference_label(raw_label)
        if not normalized_label:
            continue
        mapped = normalize_reference_label(aux_label_to_number.get(normalized_label))
        if mapped and mapped not in numbers:
            numbers.append(mapped)

    return numbers


def _extract_statement_equation_labels(statement: dict[str, Any]) -> list[str]:
    text_parts = [statement.get("statement") or "", statement.get("proof") or ""]
    text = "\n".join(part for part in text_parts if part)

    labels: list[str] = []
    for match in EQUATION_ENV_PATTERN.finditer(text):
        body = match.group("body")
        for raw_label in LABEL_RE.findall(body):
            normalized = normalize_reference_label(raw_label)
            if normalized and normalized not in labels:
                labels.append(normalized)

    return labels


def build_statement_registries(
    statements: list[dict[str, Any]],
    aux_label_to_number: dict[str, str],
) -> tuple[
    dict[str, list[int]],
    dict[tuple[str, str], list[int]],
    dict[str, list[int]],
    dict[str, list[int]],
]:
    by_label: dict[str, list[int]] = defaultdict(list)
    by_type_number: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_equation_number: dict[str, list[int]] = defaultdict(list)
    by_equation_label: dict[str, list[int]] = defaultdict(list)

    for statement in statements:
        index = statement["index"]
        label = normalize_reference_label(statement.get("label"))
        if label:
            by_label[label].append(index)
            resolved_number = normalize_reference_label(aux_label_to_number.get(label))
            if resolved_number:
                statement["_resolved_number"] = resolved_number
                normalized_type = normalize_type(statement.get("type"))
                if normalized_type:
                    by_type_number[(normalized_type, resolved_number)].append(index)

        all_labels = statement.get("_all_labels")
        if isinstance(all_labels, list):
            for raw in all_labels:
                normalized = normalize_reference_label(raw)
                if normalized and index not in by_label[normalized]:
                    by_label[normalized].append(index)

        equation_numbers = _extract_statement_equation_numbers(statement, aux_label_to_number)
        statement["_equation_numbers"] = equation_numbers
        for eq in equation_numbers:
            by_equation_number[eq].append(index)

        equation_labels = _extract_statement_equation_labels(statement)
        statement["_equation_labels"] = equation_labels
        for eq_label in equation_labels:
            by_equation_label[eq_label].append(index)

    return by_label, by_type_number, by_equation_number, by_equation_label


def _split_label_list(raw_labels: str) -> list[str]:
    labels: list[str] = []
    for token in raw_labels.split(","):
        stripped = token.strip()
        if stripped:
            labels.append(stripped)
    return labels


def extract_references_from_text(text: str, *, reference_policy: ReferencePolicy) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []

    for match in REF_COMMAND_RE.finditer(text):
        cmd = match.group("cmd")
        for label in _split_label_list(match.group("labels")):
            refs.append(
                {
                    "raw": f"\\{cmd}{{{label}}}",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                    "_ref_label": normalize_reference_label(label),
                    "_command": cmd.lower(),
                }
            )

    for parsed in find_absolute_references(text, mode=reference_policy.textual_absolute_mode):
        refs.append(
            {
                "raw": parsed["raw"],
                "kind": "absolute",
                "citation": None,
                "target": parsed["parsed_label"],
                "_parsed_type": parsed["parsed_type"],
                "_parsed_label": parsed["parsed_label"],
            }
        )

    for match in EQUATION_MENTION_RE.finditer(text):
        raw = match.group(0).strip()
        labels = parse_equation_labels(raw)
        if not labels:
            continue
        refs.append(
            {
                "raw": raw,
                "kind": "absolute",
                "citation": None,
                "target": None,
                "_equation_labels": labels,
            }
        )

    for match in CITE_COMMAND_RE.finditer(text):
        keys = _split_label_list(match.group("keys"))
        for key in keys:
            refs.append(
                {
                    "raw": f"\\cite{{{key}}}",
                    "kind": "semantic",
                    "citation": f"[{key}]",
                    "target": None,
                    "_citation_item": key,
                }
            )

    if reference_policy.enable_bracket_citations:
        for item in parse_bracket_citation_items(text):
            refs.append(
                {
                    "raw": f"[{item}]",
                    "kind": "semantic",
                    "citation": f"[{item}]",
                    "target": None,
                    "_citation_item": item,
                }
            )

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str | None]] = set()
    for ref in refs:
        key = (
            str(ref.get("kind") or ""),
            str(ref.get("raw") or ""),
            ref.get("citation") if isinstance(ref.get("citation"), str) else None,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)

    return deduped


def _mark_orphan(ref: dict[str, Any], reason: str, count: int) -> None:
    ref["target_collection"] = None
    ref["target_index"] = None
    ref["orphaned"] = True
    ref["orphan_reason"] = reason
    ref["candidate_count"] = count
    ref["resolution_status"] = "unlinked"
    ref["ref_scope"] = "math"
    ref["out_of_scope_reason"] = None


def _mark_out_of_scope(ref: dict[str, Any], reason: str) -> None:
    ref["target_collection"] = None
    ref["target_index"] = None
    ref["orphaned"] = True
    ref["orphan_reason"] = "out_of_scope"
    ref["candidate_count"] = 0
    ref["resolution_status"] = "out_of_scope"
    ref["ref_scope"] = "non_math"
    ref["out_of_scope_reason"] = reason


def _mark_non_math_orphan(ref: dict[str, Any], reason: str, count: int, scope_reason: str) -> None:
    ref["target_collection"] = None
    ref["target_index"] = None
    ref["orphaned"] = True
    ref["orphan_reason"] = reason
    ref["candidate_count"] = count
    ref["resolution_status"] = "unlinked"
    ref["ref_scope"] = "non_math"
    ref["out_of_scope_reason"] = scope_reason


def _link_statement_ref(ref: dict[str, Any], statement_index: int, target_value: str | None) -> None:
    ref["target_collection"] = "statements"
    ref["target_index"] = statement_index
    ref["target"] = target_value
    ref["orphaned"] = False
    ref["orphan_reason"] = None
    ref["candidate_count"] = 1
    ref["resolution_status"] = "linked"
    ref["ref_scope"] = "math"
    ref["out_of_scope_reason"] = None


def _link_ref_object_ref(ref: dict[str, Any], ref_object_index: int) -> None:
    ref["target_collection"] = "ref_objects"
    ref["target_index"] = ref_object_index
    ref["target"] = None
    ref["orphaned"] = False
    ref["orphan_reason"] = None
    ref["candidate_count"] = 1
    ref["resolution_status"] = "linked"
    ref["ref_scope"] = "math"
    ref["out_of_scope_reason"] = None


def _link_non_math_ref_object_ref(ref: dict[str, Any], ref_object_index: int, reason: str) -> None:
    ref["target_collection"] = "ref_objects"
    ref["target_index"] = ref_object_index
    ref["target"] = None
    ref["orphaned"] = False
    ref["orphan_reason"] = None
    ref["candidate_count"] = 1
    ref["resolution_status"] = "linked"
    ref["ref_scope"] = "non_math"
    ref["out_of_scope_reason"] = reason


def _primary_target_value(statement: dict[str, Any]) -> str | None:
    if isinstance(statement.get("_resolved_number"), str):
        return statement["_resolved_number"]
    if isinstance(statement.get("label"), str) and statement["label"].strip():
        return statement["label"].strip()
    return None


def _create_or_get_equation_ref_object(
    candidate: dict[str, Any],
    *,
    matched_display_number: str | None,
    matched_latex_label: str | None,
    ref_objects: list[dict[str, Any]],
    eq_object_index: dict[tuple[str, int, str, str], int],
) -> int:
    display_number = matched_display_number or (candidate["display_numbers"][0] if candidate["display_numbers"] else None)
    latex_label = matched_latex_label or (candidate["latex_labels"][0] if candidate["latex_labels"] else None)

    key = (
        candidate["source_file"],
        int(candidate["line_number"]),
        display_number or "",
        latex_label or "",
    )
    existing = eq_object_index.get(key)
    if existing is not None:
        return existing

    obj_index = len(ref_objects)
    ref_objects.append(
        {
            "index": obj_index,
            "object_type": "equation",
            "display_number": display_number,
            "latex_label": latex_label,
            "source_file": candidate["source_file"],
            "line_number": candidate["line_number"],
            "line_context": candidate["line_context"],
            "content_excerpt": candidate["content_excerpt"],
        }
    )
    eq_object_index[key] = obj_index
    return obj_index


def _create_or_get_bib_ref_object(
    entry: dict[str, str],
    ref_objects: list[dict[str, Any]],
    bib_object_index: dict[str, int],
) -> int:
    key = entry["bib_key"]
    existing = bib_object_index.get(key)
    if existing is not None:
        return existing

    obj_index = len(ref_objects)
    ref_objects.append(
        {
            "index": obj_index,
            "object_type": "bibliography",
            "bib_key": entry.get("bib_key"),
            "citation_marker": entry.get("citation_marker"),
            "entry_text": entry.get("entry_text"),
            "source_file": entry.get("source_file"),
        }
    )
    bib_object_index[key] = obj_index
    return obj_index


def _create_or_get_non_math_ref_object(
    candidate: dict[str, Any],
    ref_objects: list[dict[str, Any]],
    non_math_object_index: dict[tuple[str, str, str, int], int],
) -> int:
    object_type = str(candidate.get("object_type") or "")
    latex_label = str(candidate.get("latex_label") or "")
    source_file = str(candidate.get("source_file") or "")
    line_number = int(candidate.get("line_number") or 0)
    key = (object_type, latex_label, source_file, line_number)

    existing = non_math_object_index.get(key)
    if existing is not None:
        return existing

    obj_index = len(ref_objects)
    ref_objects.append(
        {
            "index": obj_index,
            "object_type": object_type,
            "latex_label": latex_label,
            "source_file": source_file,
            "line_number": line_number,
            "line_context": candidate.get("line_context"),
            "content_excerpt": candidate.get("content_excerpt"),
        }
    )
    non_math_object_index[key] = obj_index
    return obj_index


def link_references(
    statements: list[dict[str, Any]],
    *,
    equation_candidates: list[dict[str, Any]],
    bibliography_registry: dict[str, dict[str, str]],
    non_math_label_scopes: dict[str, str],
    non_math_label_objects: dict[str, list[dict[str, Any]]],
    aux_label_to_number: dict[str, str],
    aux_bib_key_to_marker: dict[str, str],
    aux_compile_available: bool,
    reference_policy: ReferencePolicy,
) -> list[dict[str, Any]]:
    (
        statement_by_label,
        statement_by_type_number,
        statement_by_equation_number,
        statement_by_equation_label,
    ) = build_statement_registries(statements, aux_label_to_number)

    equation_by_label: dict[str, list[int]] = defaultdict(list)
    equation_by_number: dict[str, list[int]] = defaultdict(list)
    for eq_idx, candidate in enumerate(equation_candidates):
        for label in candidate.get("latex_labels", []):
            equation_by_label[label].append(eq_idx)
        for number in candidate.get("display_numbers", []):
            equation_by_number[number].append(eq_idx)

    marker_to_bib_keys: dict[str, list[str]] = defaultdict(list)
    for key, marker in aux_bib_key_to_marker.items():
        marker_to_bib_keys[marker].append(key)

    ref_objects: list[dict[str, Any]] = []
    eq_object_index: dict[tuple[str, int, str, str], int] = {}
    bib_object_index: dict[str, int] = {}
    non_math_object_index: dict[tuple[str, str, str, int], int] = {}

    for statement in statements:
        raw_refs: list[dict[str, Any]] = []
        if isinstance(statement.get("statement"), str):
            raw_refs.extend(extract_references_from_text(statement["statement"], reference_policy=reference_policy))
        if isinstance(statement.get("proof"), str):
            raw_refs.extend(extract_references_from_text(statement["proof"], reference_policy=reference_policy))

        resolved_refs: list[dict[str, Any]] = []
        for ref in raw_refs:
            ref_copy = dict(ref)

            if ref_copy.get("kind") == "absolute":
                parsed_type = ref_copy.get("_parsed_type")
                parsed_label = ref_copy.get("_parsed_label")
                command_label = ref_copy.get("_ref_label")

                if isinstance(parsed_type, str) and isinstance(parsed_label, str):
                    candidates = statement_by_type_number.get((parsed_type, parsed_label), [])
                    if len(candidates) == 1:
                        target_stmt = statements[candidates[0]]
                        _link_statement_ref(ref_copy, candidates[0], _primary_target_value(target_stmt))
                        resolved_refs.append(ref_copy)
                        continue
                    if len(candidates) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(candidates))
                        resolved_refs.append(ref_copy)
                        continue

                if isinstance(command_label, str):
                    statement_candidates = statement_by_label.get(command_label, [])
                    if len(statement_candidates) == 1:
                        target_stmt = statements[statement_candidates[0]]
                        _link_statement_ref(
                            ref_copy,
                            statement_candidates[0],
                            _primary_target_value(target_stmt),
                        )
                        resolved_refs.append(ref_copy)
                        continue
                    if len(statement_candidates) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(statement_candidates))
                        resolved_refs.append(ref_copy)
                        continue

                    statement_eq_candidates = statement_by_equation_label.get(command_label, [])
                    if len(statement_eq_candidates) == 1:
                        target_stmt = statements[statement_eq_candidates[0]]
                        _link_statement_ref(
                            ref_copy,
                            statement_eq_candidates[0],
                            _primary_target_value(target_stmt),
                        )
                        resolved_refs.append(ref_copy)
                        continue
                    if len(statement_eq_candidates) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(statement_eq_candidates))
                        resolved_refs.append(ref_copy)
                        continue

                    equation_candidates_by_label = equation_by_label.get(command_label, [])
                    if len(equation_candidates_by_label) == 1:
                        eq_candidate = equation_candidates[equation_candidates_by_label[0]]
                        obj_idx = _create_or_get_equation_ref_object(
                            eq_candidate,
                            matched_display_number=None,
                            matched_latex_label=command_label,
                            ref_objects=ref_objects,
                            eq_object_index=eq_object_index,
                        )
                        _link_ref_object_ref(ref_copy, obj_idx)
                        resolved_refs.append(ref_copy)
                        continue
                    if len(equation_candidates_by_label) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(equation_candidates_by_label))
                        resolved_refs.append(ref_copy)
                        continue

                    non_math_reason = non_math_label_scopes.get(command_label)
                    if non_math_reason is not None:
                        if reference_policy.reference_scope == "math":
                            _mark_out_of_scope(ref_copy, non_math_reason)
                            resolved_refs.append(ref_copy)
                            continue

                        candidates = non_math_label_objects.get(command_label, [])
                        if len(candidates) == 1:
                            obj_idx = _create_or_get_non_math_ref_object(
                                candidates[0],
                                ref_objects=ref_objects,
                                non_math_object_index=non_math_object_index,
                            )
                            _link_non_math_ref_object_ref(ref_copy, obj_idx, non_math_reason)
                            resolved_refs.append(ref_copy)
                            continue
                        if len(candidates) > 1:
                            _mark_non_math_orphan(ref_copy, "ambiguous", len(candidates), non_math_reason)
                            resolved_refs.append(ref_copy)
                            continue

                        _mark_out_of_scope(ref_copy, non_math_reason)
                        resolved_refs.append(ref_copy)
                        continue

                equation_labels = ref_copy.get("_equation_labels")
                if not isinstance(equation_labels, list) or not equation_labels:
                    equation_labels = parse_equation_labels(str(ref_copy.get("raw") or ""))

                if equation_labels:
                    eq_label = normalize_reference_label(equation_labels[0])
                    if eq_label:
                        stmt_candidates = statement_by_equation_number.get(eq_label, [])
                        if len(stmt_candidates) == 1:
                            target_stmt = statements[stmt_candidates[0]]
                            _link_statement_ref(
                                ref_copy,
                                stmt_candidates[0],
                                _primary_target_value(target_stmt),
                            )
                            resolved_refs.append(ref_copy)
                            continue
                        if len(stmt_candidates) > 1:
                            _mark_orphan(ref_copy, "ambiguous", len(stmt_candidates))
                            resolved_refs.append(ref_copy)
                            continue

                        eq_candidates = equation_by_number.get(eq_label, [])
                        if len(eq_candidates) == 1:
                            eq_candidate = equation_candidates[eq_candidates[0]]
                            obj_idx = _create_or_get_equation_ref_object(
                                eq_candidate,
                                matched_display_number=eq_label,
                                matched_latex_label=None,
                                ref_objects=ref_objects,
                                eq_object_index=eq_object_index,
                            )
                            _link_ref_object_ref(ref_copy, obj_idx)
                            resolved_refs.append(ref_copy)
                            continue
                        if len(eq_candidates) > 1:
                            _mark_orphan(ref_copy, "ambiguous", len(eq_candidates))
                            resolved_refs.append(ref_copy)
                            continue

                        _mark_orphan(ref_copy, "not_found", 0)
                        resolved_refs.append(ref_copy)
                        continue

                if isinstance(command_label, str) and not aux_compile_available:
                    _mark_orphan(ref_copy, "compile_unavailable", 0)
                else:
                    _mark_orphan(ref_copy, "not_found", 0)

                resolved_refs.append(ref_copy)
                continue

            if ref_copy.get("kind") == "semantic":
                citation_item = ref_copy.get("_citation_item")
                bib_entry: dict[str, str] | None = None
                candidate_keys: list[str] = []

                if isinstance(citation_item, str) and citation_item:
                    if citation_item in bibliography_registry:
                        candidate_keys = [citation_item]
                    elif citation_item.isdigit() and citation_item in marker_to_bib_keys:
                        candidate_keys = marker_to_bib_keys[citation_item]
                    elif citation_item.startswith("[") and citation_item.endswith("]"):
                        token = citation_item.strip("[]")
                        if token in bibliography_registry:
                            candidate_keys = [token]

                if len(candidate_keys) == 1:
                    bib_entry = bibliography_registry.get(candidate_keys[0])
                elif len(candidate_keys) > 1:
                    _mark_orphan(ref_copy, "ambiguous", len(candidate_keys))
                    resolved_refs.append(ref_copy)
                    continue

                if bib_entry is not None:
                    obj_idx = _create_or_get_bib_ref_object(
                        bib_entry,
                        ref_objects=ref_objects,
                        bib_object_index=bib_object_index,
                    )
                    _link_ref_object_ref(ref_copy, obj_idx)
                else:
                    _mark_orphan(ref_copy, "not_found", 0)

                resolved_refs.append(ref_copy)
                continue

            _mark_orphan(ref_copy, "not_found", 0)
            resolved_refs.append(ref_copy)

        cleaned_refs: list[dict[str, Any]] = []
        for ref in resolved_refs:
            cleaned = {k: v for k, v in ref.items() if not k.startswith("_")}
            cleaned_refs.append(cleaned)
        statement["references"] = cleaned_refs

    return ref_objects


def _strip_internal_statement_fields(statements: list[dict[str, Any]]) -> None:
    for statement in statements:
        for key in list(statement.keys()):
            if key.startswith("_"):
                del statement[key]


def process_paper(
    paper_id: str,
    data_dir: Path,
    cleanup: bool = False,
    *,
    compile_aux: bool = True,
    reference_policy: ReferencePolicy | None = None,
) -> dict | None:
    print(f"Processing paper: {paper_id}")
    effective_policy = reference_policy or ReferencePolicy()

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

    all_statements: list[dict[str, Any]] = []
    source_file_names: list[str] = []
    raw_tex_contents: dict[Path, str] = {}
    normalized_tex_contents: dict[Path, str] = {}
    tex_contents: dict[str, str] = {}

    for tex_file in tex_files:
        try:
            raw_content = tex_file.read_text(encoding="utf-8", errors="replace")
            normalized_content = normalize_shorthand_env_endings(raw_content)
            raw_tex_contents[tex_file] = raw_content
            normalized_tex_contents[tex_file] = normalized_content
            source_file_names.append(tex_file.name)
            tex_contents[tex_file.name] = normalized_content
            print(f"    Loaded {tex_file.name}")
        except Exception as exc:
            print(f"    Error reading {tex_file}: {exc}")

    statement_env_names, statement_env_to_type = discover_statement_environments(tex_contents)

    for tex_file in tex_files:
        raw_content = raw_tex_contents.get(tex_file)
        normalized_content = normalized_tex_contents.get(tex_file)
        if raw_content is None or normalized_content is None:
            continue
        statements = parse_statements(
            raw_content,
            tex_file,
            normalized_content=normalized_content,
            statement_env_names=statement_env_names,
            statement_env_to_type=statement_env_to_type,
        )
        all_statements.extend(statements)
        print(f"    {tex_file.name}: {len(statements)} statements")

    if len(source_file_names) > 1:
        seen: dict[tuple[str, str], str] = {}
        unique: list[dict[str, Any]] = []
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

    for idx, stmt in enumerate(all_statements):
        stmt["index"] = idx

    aux_label_to_number: dict[str, str] = {}
    aux_bib_key_to_marker: dict[str, str] = {}
    aux_compile_available = False
    aux_compile_info: dict[str, Any] = {
        "available": False,
        "engine": None,
        "attempts": 0,
        "had_errors": False,
    }
    if compile_aux:
        aux_label_to_number, aux_bib_key_to_marker, aux_compile_available, aux_compile_info = compile_aux_mappings(
            source_dir, tex_files
        )

    blocked_spans = _collect_blocked_spans(all_statements)
    equation_candidates: list[dict[str, Any]] = []
    for source_file, content in tex_contents.items():
        equation_candidates.extend(
            extract_equation_candidates(
                content,
                source_file,
                blocked_spans.get(source_file, []),
                aux_label_to_number,
            )
        )

    bibliography_registry = extract_bibliography_registry(source_dir, tex_contents, aux_bib_key_to_marker)
    non_math_label_scopes = collect_non_math_label_scopes(tex_contents)
    non_math_label_objects = collect_non_math_label_objects(tex_contents)

    ref_objects = link_references(
        all_statements,
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry,
        non_math_label_scopes=non_math_label_scopes,
        non_math_label_objects=non_math_label_objects,
        aux_label_to_number=aux_label_to_number,
        aux_bib_key_to_marker=aux_bib_key_to_marker,
        aux_compile_available=aux_compile_available,
        reference_policy=effective_policy,
    )

    _strip_internal_statement_fields(all_statements)

    result = {
        "paper_id": paper_id,
        "source_files": source_file_names,
        "statements": all_statements,
        "ref_objects": ref_objects,
        "aux_compile": aux_compile_info,
    }

    output_file = paper_dir / "statements.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_file}")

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
    data_dir: Path,
    subdir: str | None = None,
    cleanup: bool = False,
    *,
    compile_aux: bool = True,
    reference_policy: ReferencePolicy | None = None,
) -> list[dict]:
    results = []

    if subdir:
        bucket_dir = data_dir / subdir
        if not bucket_dir.exists() or not bucket_dir.is_dir():
            print(f"Error: Subdirectory not found: {subdir}")
            return []
        dirs_to_process = [bucket_dir]
    else:
        dirs_to_process = sorted([d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])

    for bucket_dir in dirs_to_process:
        print(f"Processing directory: {bucket_dir.name}")
        for paper_dir in sorted(bucket_dir.iterdir()):
            if not paper_dir.is_dir():
                continue

            paper_id = paper_dir.name
            result = process_paper(
                paper_id,
                data_dir,
                cleanup=cleanup,
                compile_aux=compile_aux,
                reference_policy=reference_policy,
            )
            if result:
                results.append(result)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract mathematical statements and link references from arXiv LaTeX source files"
    )
    parser.add_argument("--paper-id", help="Process a specific paper ID (e.g., 2012.40007)")
    parser.add_argument("--all", action="store_true", help="Process all papers in the data directory")
    parser.add_argument("--subdir", help="Process a specific subdirectory (e.g., '101-200')")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Path to the data directory (default: ./data)",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete extracted source directory and source archive after processing",
    )
    parser.add_argument(
        "--no-aux-compile",
        action="store_true",
        help="Disable best-effort pdflatex aux extraction",
    )
    parser.add_argument(
        "--reference-profile",
        choices=["gold", "legacy"],
        default="gold",
        help="Reference extraction profile (default: gold)",
    )
    parser.add_argument(
        "--enable-bracket-citations",
        action="store_true",
        help="Enable bracket citation parsing like [12] and [smith24] in gold profile",
    )
    parser.add_argument(
        "--textual-absolute-mode",
        choices=["guarded", "legacy", "off"],
        help="Textual absolute reference parsing mode (gold defaults to guarded, legacy defaults to legacy)",
    )
    parser.add_argument(
        "--reference-scope",
        choices=["math", "all"],
        default="math",
        help="Reference resolution scope: math-only (default) or include non-math objects (all)",
    )

    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        return 1

    compile_aux = not args.no_aux_compile
    reference_policy = build_reference_policy(
        args.reference_profile,
        enable_bracket_citations=args.enable_bracket_citations,
        textual_absolute_mode=args.textual_absolute_mode,
        reference_scope=args.reference_scope,
    )

    if args.paper_id:
        result = process_paper(
            args.paper_id,
            args.data_dir,
            cleanup=args.cleanup,
            compile_aux=compile_aux,
            reference_policy=reference_policy,
        )
        if result:
            print(f"\nExtracted {len(result['statements'])} statements")
        return 0 if result else 1

    if args.subdir:
        results = process_all_papers(
            args.data_dir,
            subdir=args.subdir,
            cleanup=args.cleanup,
            compile_aux=compile_aux,
            reference_policy=reference_policy,
        )
        total_statements = sum(len(r["statements"]) for r in results)
        print(f"\nProcessed {len(results)} papers, extracted {total_statements} statements")
        return 0

    if args.all:
        results = process_all_papers(
            args.data_dir,
            cleanup=args.cleanup,
            compile_aux=compile_aux,
            reference_policy=reference_policy,
        )
        total_statements = sum(len(r["statements"]) for r in results)
        print(f"\nProcessed {len(results)} papers, extracted {total_statements} statements")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
