#!/usr/bin/env python3
"""
Verify gold statements (data/.../statements.json) against LLM output JSON files.

This script compares each gold statement to the union of statements in:
processed_output/.../llm_output/*.json

Matching is type-aware and order-aware:
- Statements are matched in gold order.
- Candidate stream is ordered by part number and in-file index.
- Matching is monotonic (forward-only), with configurable lookahead + recovery.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from rapidfuzz import fuzz


TYPE_ALIASES: dict[str, str] = {
    "thm": "theorem",
    "lem": "lemma",
    "prop": "proposition",
    "cor": "corollary",
    "def": "definition",
    "defn": "definition",
    "ex": "example",
    "rem": "remark",
}

STRICTNESS_PRESETS: dict[str, dict[str, float]] = {
    "balanced": {
        "min_composite": 78.0,
        "min_token_set": 72.0,
        "min_partial": 86.0,
        "min_len_ratio": 0.60,
    },
    "strict": {
        "min_composite": 84.0,
        "min_token_set": 78.0,
        "min_partial": 90.0,
        "min_len_ratio": 0.70,
    },
    "lenient": {
        "min_composite": 72.0,
        "min_token_set": 64.0,
        "min_partial": 78.0,
        "min_len_ratio": 0.50,
    },
}

FORMAT_COMMAND_RE = re.compile(
    r"\\(?:operatorname|mathrm|mathbf|mathit|text|textrm|mathbb|mathcal|mathsf|mathtt|boldsymbol|bm|emph)\s*\{([^{}]*)\}"
)
BEGIN_END_RE = re.compile(r"\\(?:begin|end)\{[^}]+\}")
PART_NUMBER_RE = re.compile(r"_part_(\d+)\.json$")
SPACED_LETTER_RE = re.compile(r"\b(?:[a-zA-Z]\s+){2,}[a-zA-Z]\b")
LATEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
LATEX_CITE_RE = re.compile(r"\\cite[a-zA-Z*]*\{[^}]*\}")
BRACKET_CITE_RE = re.compile(r"\[(?:\s*\d+\s*(?:,\s*\d+\s*)*)\]")
LATEX_REF_RE = re.compile(r"\\(?:eqref|ref|label|thlabel|autoref|cref|Cref|pageref|vref)\{[^}]*\}")
LEADING_LABEL_RE = re.compile(
    r"^\s*(?:"
    r"definition|notation|algorithm|example|remark|assumption|observation|"
    r"lemma|proposition|theorem|corollary|conjecture|claim|problem|exercise"
    r")\s+\d+(?:\.\d+)*(?:\s*\([^)]*\))?\.?\s*",
    re.IGNORECASE,
)
LATEX_GENERIC_COMMAND_RE = re.compile(r"\\([a-zA-Z]+)\*?")

LATEX_COMMAND_TOKEN_MAP: dict[str, str] = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon",
    "varepsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "vartheta": "theta",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "pi": "pi",
    "varpi": "pi",
    "rho": "rho",
    "varrho": "rho",
    "sigma": "sigma",
    "varsigma": "sigma",
    "tau": "tau",
    "upsilon": "upsilon",
    "phi": "phi",
    "varphi": "phi",
    "chi": "chi",
    "psi": "psi",
    "omega": "omega",
    "infty": "infty",
    "leq": "le",
    "leqslant": "le",
    "geq": "ge",
    "geqslant": "ge",
}

COVERAGE_MIN_COMPOSITE = 84.0
COVERAGE_MIN_TOKEN_SET = 88.0
COVERAGE_MIN_RECALL = 0.82


@dataclass
class ThresholdConfig:
    min_composite: float
    min_token_set: float
    min_partial: float
    min_len_ratio: float


@dataclass
class GoldStatement:
    index: int
    statement_type: str
    content_raw: str
    content_norm: str
    label: str | None
    line_number: int | None


@dataclass
class Candidate:
    global_index: int
    statement_type: str
    statement_raw: str
    statement_norm: str
    part_file: str
    part_number: int
    index_in_part: int


@dataclass
class ScoredCandidate:
    index: int
    candidate: Candidate
    metrics: dict[str, float]


def canonicalize_type(statement_type: Any) -> str:
    value = str(statement_type or "").strip().lower()
    return TYPE_ALIASES.get(value, value)


def _join_spaced_letters(match: re.Match[str]) -> str:
    return match.group(0).replace(" ", "")


def _normalize_latex_command(match: re.Match[str]) -> str:
    token = LATEX_COMMAND_TOKEN_MAP.get(match.group(1), "")
    return f" {token} " if token else " "


def normalize_statement_text(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    # Remove LaTeX comments and leading explicit labels before lexical normalization.
    s = "\n".join(LATEX_COMMENT_RE.sub(" ", line) for line in s.splitlines())
    s = LEADING_LABEL_RE.sub("", s)
    s = LATEX_CITE_RE.sub(" ", s)
    s = BRACKET_CITE_RE.sub(" ", s)
    s = LATEX_REF_RE.sub(" ", s)
    s = s.lower()
    s = s.replace("\n", " ")
    s = s.replace(">=", " ge ").replace("=>", " ge ")
    s = s.replace("<=", " le ").replace("=<", " le ")
    s = s.replace("$$", " ")
    s = s.replace("$", " ")
    s = s.replace("\\(", " ").replace("\\)", " ")
    s = s.replace("\\[", " ").replace("\\]", " ")
    s = BEGIN_END_RE.sub(" ", s)
    s = s.replace(r"\left", " ").replace(r"\right", " ")

    # Repeatedly unwrap common formatting commands.
    prev = None
    while prev != s:
        prev = s
        s = FORMAT_COMMAND_RE.sub(r" \1 ", s)

    # Preserve semantic commands while dropping wrapper-only / unknown command names.
    s = LATEX_GENERIC_COMMAND_RE.sub(_normalize_latex_command, s)
    s = re.sub(r"\\[,;:!]", " ", s)
    s = re.sub(r"\\.", " ", s)
    s = s.replace("_", " ")
    s = s.replace("{", " ").replace("}", " ")
    s = SPACED_LETTER_RE.sub(_join_spaced_letters, s)
    s = re.sub(r"[^a-z0-9_]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def score_statements(gold_norm: str, pred_norm: str) -> dict[str, float]:
    if not gold_norm and not pred_norm:
        return {
            "token_set_ratio": 100.0,
            "token_ratio": 100.0,
            "partial_ratio": 100.0,
            "composite": 100.0,
            "len_ratio": 1.0,
            "token_recall": 1.0,
            "token_precision": 1.0,
        }

    token_set_ratio = float(fuzz.token_set_ratio(gold_norm, pred_norm))
    token_ratio = float(fuzz.token_ratio(gold_norm, pred_norm))
    partial_ratio = float(fuzz.partial_ratio(gold_norm, pred_norm))
    len_ratio = (len(pred_norm) / len(gold_norm)) if gold_norm else 0.0
    composite = 0.50 * token_set_ratio + 0.25 * token_ratio + 0.25 * partial_ratio
    gold_tokens = set(gold_norm.split())
    pred_tokens = set(pred_norm.split())
    overlap = len(gold_tokens & pred_tokens)
    token_recall = (overlap / len(gold_tokens)) if gold_tokens else 1.0
    token_precision = (overlap / len(pred_tokens)) if pred_tokens else 1.0

    return {
        "token_set_ratio": token_set_ratio,
        "token_ratio": token_ratio,
        "partial_ratio": partial_ratio,
        "composite": composite,
        "len_ratio": len_ratio,
        "token_recall": token_recall,
        "token_precision": token_precision,
    }


def is_full_match(metrics: dict[str, float], cfg: ThresholdConfig) -> bool:
    return (
        metrics["composite"] >= cfg.min_composite
        and metrics["token_set_ratio"] >= cfg.min_token_set
        and metrics["partial_ratio"] >= cfg.min_partial
        and metrics["len_ratio"] >= cfg.min_len_ratio
    )


def is_covered_match(metrics: dict[str, float], cfg: ThresholdConfig) -> bool:
    return (
        metrics["composite"] >= COVERAGE_MIN_COMPOSITE
        and metrics["token_set_ratio"] >= COVERAGE_MIN_TOKEN_SET
        and metrics["token_recall"] >= COVERAGE_MIN_RECALL
        and metrics["len_ratio"] >= cfg.min_len_ratio
    )


def is_truncated_like(metrics: dict[str, float], cfg: ThresholdConfig) -> bool:
    min_partial = max(88.0, cfg.min_partial)
    return metrics["partial_ratio"] >= min_partial and metrics["len_ratio"] < cfg.min_len_ratio


def clip_text(text: str, size: int = 220) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= size else compact[: size - 3] + "..."


def get_threshold_config(
    strictness: str,
    min_composite: float | None,
    min_token_set: float | None,
    min_partial: float | None,
    min_len_ratio: float | None,
) -> ThresholdConfig:
    base = STRICTNESS_PRESETS[strictness]
    return ThresholdConfig(
        min_composite=min_composite if min_composite is not None else base["min_composite"],
        min_token_set=min_token_set if min_token_set is not None else base["min_token_set"],
        min_partial=min_partial if min_partial is not None else base["min_partial"],
        min_len_ratio=min_len_ratio if min_len_ratio is not None else base["min_len_ratio"],
    )


def get_part_number(json_path: Path) -> int:
    match = PART_NUMBER_RE.search(json_path.name)
    return int(match.group(1)) if match else 10**9


def find_statements_file(paper_id: str, data_dir: Path) -> Path | None:
    # 1. Try direct path (e.g. if data_dir is the paper folder or bucket folder)
    candidate = data_dir / paper_id / "statements.json"
    if candidate.exists():
        return candidate
    
    # 2. Try generic recursive search for correct file structure
    #    We look for .../paper_id/statements.json
    matches = list(data_dir.rglob(f"{paper_id}/statements.json"))
    if matches:
        return matches[0]

    return None


def find_all_statements_files(data_dir: Path) -> list[Path]:
    # Use rglob to find statements.json at any depth
    files = sorted(data_dir.rglob("statements.json"))
    return [path for path in files if path.is_file()]


def find_llm_output_dirs(paper_id: str, processed_dir: Path) -> list[Path]:
    paths = {
        path
        for pattern in (
            f"{paper_id}/{paper_id}/{paper_id}/llm_output",
            f"*/{paper_id}/{paper_id}/{paper_id}/llm_output",
        )
        for path in processed_dir.glob(pattern)
        if path.is_dir()
    }
    return sorted(paths)


def load_gold_statements(statements_path: Path) -> list[GoldStatement]:
    with open(statements_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results: list[GoldStatement] = []
    for idx, item in enumerate(data.get("statements", []), start=1):
        raw_content = str(item.get("content", ""))
        results.append(
            GoldStatement(
                index=idx,
                statement_type=canonicalize_type(item.get("type", "")),
                content_raw=raw_content,
                content_norm=normalize_statement_text(raw_content),
                label=item.get("label"),
                line_number=item.get("line_number"),
            )
        )
    return results


def load_candidates(llm_output_dirs: list[Path]) -> tuple[list[Candidate], list[dict[str, str]], int]:
    parse_errors: list[dict[str, str]] = []
    candidates: list[Candidate] = []
    output_files_count = 0
    global_index = 0

    for llm_output_dir in llm_output_dirs:
        json_files = sorted(
            (
                p
                for p in llm_output_dir.glob("*.json")
                if not p.name.startswith("verification_report")
            ),
            key=lambda p: (get_part_number(p), p.name),
        )
        for json_path in json_files:
            output_files_count += 1
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception as exc:
                parse_errors.append({"file": str(json_path), "error": f"invalid_json: {exc}"})
                continue

            response = payload.get("response")
            if not isinstance(response, list):
                parse_errors.append({"file": str(json_path), "error": "response_not_list"})
                continue

            part_number = get_part_number(json_path)
            for idx, item in enumerate(response):
                if not isinstance(item, dict):
                    continue
                statement = item.get("statement")
                statement_type = item.get("type")
                if not isinstance(statement, str) or not isinstance(statement_type, str):
                    continue
                candidate = Candidate(
                    global_index=global_index,
                    statement_type=canonicalize_type(statement_type),
                    statement_raw=statement,
                    statement_norm=normalize_statement_text(statement),
                    part_file=json_path.name,
                    part_number=part_number,
                    index_in_part=idx,
                )
                candidates.append(candidate)
                global_index += 1

    candidates.sort(key=lambda c: (c.part_number, c.part_file, c.index_in_part))
    for idx, candidate in enumerate(candidates):
        candidate.global_index = idx

    return candidates, parse_errors, output_files_count


class ParseabilityError(RuntimeError):
    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        super().__init__(f"Found {len(errors)} unparseable llm_output file(s)")


def collect_parseability_errors(llm_output_dirs: list[Path]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for llm_output_dir in llm_output_dirs:
        json_files = sorted(
            (
                p
                for p in llm_output_dir.glob("*.json")
                if not p.name.startswith("verification_report")
            ),
            key=lambda p: (get_part_number(p), p.name),
        )
        for json_path in json_files:
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception as exc:
                errors.append({"file": str(json_path), "error": f"invalid_json: {exc}"})
                continue

            response = payload.get("response")
            if not isinstance(response, list):
                errors.append({"file": str(json_path), "error": "response_not_list"})
    return errors


def choose_best_candidate(
    gold: GoldStatement,
    candidates: list[Candidate],
    indices: Iterable[int],
    predicate: Callable[[Candidate], bool],
    cfg: ThresholdConfig,
) -> tuple[ScoredCandidate | None, ScoredCandidate | None, ScoredCandidate | None]:
    best_any: ScoredCandidate | None = None
    best_strict: ScoredCandidate | None = None
    best_covered: ScoredCandidate | None = None

    for idx in indices:
        candidate = candidates[idx]
        if not predicate(candidate):
            continue
        metrics = score_statements(gold.content_norm, candidate.statement_norm)
        scored = ScoredCandidate(index=idx, candidate=candidate, metrics=metrics)

        if best_any is None or scored.metrics["composite"] > best_any.metrics["composite"]:
            best_any = scored

        if is_full_match(metrics, cfg):
            if best_strict is None or scored.metrics["composite"] > best_strict.metrics["composite"]:
                best_strict = scored

        if is_covered_match(metrics, cfg):
            if best_covered is None or scored.metrics["composite"] > best_covered.metrics["composite"]:
                best_covered = scored

    return best_any, best_strict, best_covered


def choose_earliest_acceptable_candidate(
    gold: GoldStatement,
    candidates: list[Candidate],
    indices: Iterable[int],
    predicate: Callable[[Candidate], bool],
    cfg: ThresholdConfig,
) -> tuple[ScoredCandidate | None, ScoredCandidate | None]:
    first_strict: ScoredCandidate | None = None
    first_covered: ScoredCandidate | None = None

    for idx in indices:
        candidate = candidates[idx]
        if not predicate(candidate):
            continue
        metrics = score_statements(gold.content_norm, candidate.statement_norm)
        scored = ScoredCandidate(index=idx, candidate=candidate, metrics=metrics)

        if first_strict is None and is_full_match(metrics, cfg):
            first_strict = scored
            break
        if first_covered is None and is_covered_match(metrics, cfg):
            first_covered = scored

    return first_strict, first_covered


def scored_to_report(scored: ScoredCandidate | None) -> dict[str, Any] | None:
    if scored is None:
        return None
    return {
        "part_file": scored.candidate.part_file,
        "part_number": scored.candidate.part_number,
        "index_in_part": scored.candidate.index_in_part,
        "global_index": scored.candidate.global_index,
        "type": scored.candidate.statement_type,
        "excerpt": clip_text(scored.candidate.statement_raw),
        "metrics": {
            "composite": round(scored.metrics["composite"], 4),
            "token_set_ratio": round(scored.metrics["token_set_ratio"], 4),
            "token_ratio": round(scored.metrics["token_ratio"], 4),
            "partial_ratio": round(scored.metrics["partial_ratio"], 4),
            "len_ratio": round(scored.metrics["len_ratio"], 4),
            "token_recall": round(scored.metrics["token_recall"], 4),
            "token_precision": round(scored.metrics["token_precision"], 4),
        },
    }


def _hopcroft_karp_max_matching(
    adjacency: list[list[int]],
    right_count: int,
) -> list[int]:
    """Return left-to-right matches as right index or -1."""
    left_count = len(adjacency)
    pair_left = [-1] * left_count
    pair_right = [-1] * right_count
    dist = [0] * left_count
    inf = 10**9

    def bfs() -> bool:
        queue: list[int] = []
        head = 0
        found_augmenting = False
        for left in range(left_count):
            if pair_left[left] == -1:
                dist[left] = 0
                queue.append(left)
            else:
                dist[left] = inf

        while head < len(queue):
            left = queue[head]
            head += 1
            for right in adjacency[left]:
                paired_left = pair_right[right]
                if paired_left == -1:
                    found_augmenting = True
                elif dist[paired_left] == inf:
                    dist[paired_left] = dist[left] + 1
                    queue.append(paired_left)
        return found_augmenting

    def dfs(left: int) -> bool:
        for right in adjacency[left]:
            paired_left = pair_right[right]
            if paired_left == -1 or (dist[paired_left] == dist[left] + 1 and dfs(paired_left)):
                pair_left[left] = right
                pair_right[right] = left
                return True
        dist[left] = inf
        return False

    while bfs():
        for left in range(left_count):
            if pair_left[left] == -1:
                dfs(left)
    return pair_left


def apply_second_pass_reorder_recovery(
    results: list[dict[str, Any]],
    gold_statements: list[GoldStatement],
    candidates: list[Candidate],
    cfg: ThresholdConfig,
    used_candidate_indices: set[int],
) -> None:
    missing_positions = [idx for idx, item in enumerate(results) if item["result"] == "missing"]
    if not missing_positions:
        return

    gold_by_index = {gold.index: gold for gold in gold_statements}
    available_candidates = [idx for idx in range(len(candidates)) if idx not in used_candidate_indices]
    if not available_candidates:
        return

    candidate_local_index = {candidate_idx: local_idx for local_idx, candidate_idx in enumerate(available_candidates)}
    adjacency: list[list[int]] = []
    scored_edges: list[dict[int, ScoredCandidate]] = []

    for position in missing_positions:
        result = results[position]
        gold = gold_by_index.get(result["gold_index"])
        if gold is None:
            adjacency.append([])
            scored_edges.append({})
            continue

        neighbors: list[int] = []
        scored_by_local: dict[int, ScoredCandidate] = {}
        for candidate_idx in available_candidates:
            candidate = candidates[candidate_idx]
            if candidate.statement_type != gold.statement_type:
                continue
            metrics = score_statements(gold.content_norm, candidate.statement_norm)
            if not is_full_match(metrics, cfg):
                continue
            local_idx = candidate_local_index[candidate_idx]
            neighbors.append(local_idx)
            scored_by_local[local_idx] = ScoredCandidate(index=candidate_idx, candidate=candidate, metrics=metrics)

        neighbors.sort()
        adjacency.append(neighbors)
        scored_edges.append(scored_by_local)

    if not any(adjacency):
        return

    matching = _hopcroft_karp_max_matching(adjacency, len(available_candidates))

    for left_idx, right_local_idx in enumerate(matching):
        if right_local_idx == -1:
            continue
        position = missing_positions[left_idx]
        scored = scored_edges[left_idx].get(right_local_idx)
        if scored is None:
            continue

        used_candidate_indices.add(scored.index)
        results[position]["result"] = "matched"
        results[position]["reason"] = "matched_second_pass_reorder"
        results[position]["match_quality"] = "exact"
        results[position]["recovered_out_of_window"] = False
        results[position]["best_same_type_candidate"] = scored_to_report(scored)
        results[position]["coverage_metrics"] = {
            "token_recall": round(scored.metrics["token_recall"], 4),
            "token_precision": round(scored.metrics["token_precision"], 4),
            "accepted_by": "strict",
        }


def compare_paper(
    gold_statements: list[GoldStatement],
    candidates: list[Candidate],
    cfg: ThresholdConfig,
    lookahead: int,
    in_window_selection: Literal["earliest_acceptable", "best_composite"] = "earliest_acceptable",
    reorder_recovery: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    cursor = 0
    total_candidates = len(candidates)
    used_candidate_indices: set[int] = set()

    for gold in gold_statements:
        cursor_start = cursor
        window_end = min(total_candidates, cursor + max(1, lookahead))

        same_type = lambda c: c.statement_type == gold.statement_type
        cross_type = lambda c: c.statement_type != gold.statement_type

        best_window_same, strict_window_same, covered_window_same = choose_best_candidate(
            gold, candidates, range(cursor, window_end), same_type, cfg
        )
        if in_window_selection == "earliest_acceptable":
            strict_window_same, covered_window_same = choose_earliest_acceptable_candidate(
                gold, candidates, range(cursor, window_end), same_type, cfg
            )

        matched: ScoredCandidate | None = strict_window_same or covered_window_same
        match_quality = "exact" if strict_window_same is not None else ("covered" if covered_window_same is not None else "none")
        recovered_out_of_window = False

        if matched is None:
            _, strict_recovery_same, covered_recovery_same = choose_best_candidate(
                gold, candidates, range(window_end, total_candidates), same_type, cfg
            )
            if strict_recovery_same is not None:
                matched = strict_recovery_same
                match_quality = "exact"
                recovered_out_of_window = True
            elif covered_recovery_same is not None:
                matched = covered_recovery_same
                match_quality = "covered"
                recovered_out_of_window = True

        best_same_forward, _, _ = choose_best_candidate(
            gold, candidates, range(cursor_start, total_candidates), same_type, cfg
        )
        best_cross_forward, best_cross_strict, _ = choose_best_candidate(
            gold, candidates, range(cursor_start, total_candidates), cross_type, cfg
        )

        if matched is not None:
            result = "matched" if match_quality == "exact" else "covered"
            reason = "matched_same_type" if match_quality == "exact" else "covered_same_type"
            if recovered_out_of_window:
                reason = "matched_in_later_part" if match_quality == "exact" else "covered_in_later_part"
            cursor = matched.index + 1
            used_candidate_indices.add(matched.index)
            best_same_for_report = matched
        else:
            best_same_for_report = best_same_forward or best_window_same
            if best_same_for_report is not None and is_truncated_like(best_same_for_report.metrics, cfg):
                result = "truncated_like"
                reason = "high_partial_low_length_ratio"
            elif best_cross_strict is not None:
                result = "type_mismatch"
                reason = "cross_type_match_without_same_type_match"
            else:
                result = "missing"
                reason = "no_acceptable_same_type_match"
            match_quality = "none"

        coverage_metrics: dict[str, Any] | None = None
        if best_same_for_report is not None:
            accepted_by = "none"
            if is_full_match(best_same_for_report.metrics, cfg):
                accepted_by = "strict"
            elif is_covered_match(best_same_for_report.metrics, cfg):
                accepted_by = "coverage_tier"
            coverage_metrics = {
                "token_recall": round(best_same_for_report.metrics["token_recall"], 4),
                "token_precision": round(best_same_for_report.metrics["token_precision"], 4),
                "accepted_by": accepted_by,
            }

        results.append(
            {
                "gold_index": gold.index,
                "gold_type": gold.statement_type,
                "gold_label": gold.label,
                "gold_line_number": gold.line_number,
                "gold_excerpt": clip_text(gold.content_raw),
                "result": result,
                "reason": reason,
                "match_quality": match_quality,
                "coverage_metrics": coverage_metrics,
                "recovered_out_of_window": recovered_out_of_window,
                "best_same_type_candidate": scored_to_report(best_same_for_report),
                "best_cross_type_candidate": scored_to_report(best_cross_forward),
            }
        )

    if reorder_recovery:
        apply_second_pass_reorder_recovery(
            results=results,
            gold_statements=gold_statements,
            candidates=candidates,
            cfg=cfg,
            used_candidate_indices=used_candidate_indices,
        )

    return results


def summarize_matches(matches: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "gold_total": len(matches),
        "matched_exact": 0,
        "matched_covered": 0,
        "matched_total": 0,
        "matched_full": 0,
        "missing": 0,
        "truncated_like": 0,
        "type_mismatch_only": 0,
        "unmatched_total": 0,
    }
    for item in matches:
        result = item["result"]
        if result == "matched":
            summary["matched_exact"] += 1
            summary["matched_full"] += 1
            summary["matched_total"] += 1
        elif result == "covered":
            summary["matched_covered"] += 1
            summary["matched_total"] += 1
        elif result == "missing":
            summary["missing"] += 1
        elif result == "truncated_like":
            summary["truncated_like"] += 1
        elif result == "type_mismatch":
            summary["type_mismatch_only"] += 1
    summary["unmatched_total"] = summary["gold_total"] - summary["matched_total"]
    return summary


def resolve_report_path(
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    llm_output_dirs: list[Path],
    report_name: str,
) -> Path:
    if llm_output_dirs:
        report_dir = llm_output_dirs[0]
    else:
        bucket = statements_path.parent.parent.name
        report_dir = processed_dir / bucket / paper_id / paper_id / paper_id / "llm_output"
        report_dir.mkdir(parents=True, exist_ok=True)
    return report_dir / report_name


def verify_paper(
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    cfg: ThresholdConfig,
    lookahead: int,
    report_name: str,
    in_window_selection: Literal["earliest_acceptable", "best_composite"] = "earliest_acceptable",
    strictness: Literal["balanced", "strict", "lenient"] = "balanced",
    accept_covered: bool | None = None,
    reorder_recovery: bool | None = None,
) -> dict[str, Any]:
    accept_covered_effective = (strictness == "lenient") if accept_covered is None else accept_covered
    reorder_recovery_effective = (strictness == "lenient") if reorder_recovery is None else reorder_recovery
    gold_statements = load_gold_statements(statements_path)
    llm_output_dirs = find_llm_output_dirs(paper_id, processed_dir)
    parseability_errors = collect_parseability_errors(llm_output_dirs)
    if parseability_errors:
        raise ParseabilityError(parseability_errors)
    candidates, parse_errors, output_files_count = load_candidates(llm_output_dirs)
    matches = compare_paper(
        gold_statements,
        candidates,
        cfg,
        lookahead,
        in_window_selection=in_window_selection,
        reorder_recovery=reorder_recovery_effective,
    )
    summary = summarize_matches(matches)
    summary["output_total"] = len(candidates)
    summary["output_files"] = output_files_count
    summary["parse_errors"] = len(parse_errors)

    status_strict = "pass"
    if (
        summary["missing"] > 0
        or summary["truncated_like"] > 0
        or summary["type_mismatch_only"] > 0
        or (summary["matched_covered"] > 0 and not accept_covered_effective)
    ):
        status_strict = "fail"

    status_coverage = "pass"
    if (
        summary["missing"] > 0
        or summary["truncated_like"] > 0
        or summary["type_mismatch_only"] > 0
    ):
        status_coverage = "fail"

    report = {
        "paper_id": paper_id,
        "status": status_strict,
        "status_strict": status_strict,
        "status_coverage": status_coverage,
        "summary": summary,
        "config": {
            "strictness_thresholds": {
                "min_composite": cfg.min_composite,
                "min_token_set": cfg.min_token_set,
                "min_partial": cfg.min_partial,
                "min_len_ratio": cfg.min_len_ratio,
            },
            "coverage_thresholds": {
                "min_composite": COVERAGE_MIN_COMPOSITE,
                "min_token_set": COVERAGE_MIN_TOKEN_SET,
                "min_token_recall": COVERAGE_MIN_RECALL,
                "min_len_ratio": cfg.min_len_ratio,
            },
            "lookahead": lookahead,
            "in_window_selection": in_window_selection,
            "strictness": strictness,
            "accept_covered": accept_covered_effective,
            "reorder_recovery": reorder_recovery_effective,
        },
        "parse_errors": parse_errors,
        "matches": matches,
    }

    report_path = resolve_report_path(paper_id, statements_path, processed_dir, llm_output_dirs, report_name)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if status_strict == "pass":
        print(
            f"PASS {paper_id} matched_exact={summary['matched_exact']}/{summary['gold_total']} "
            f"matched_covered={summary['matched_covered']}"
        )
    else:
        print(
            f"FAIL {paper_id} missing={summary['missing']} truncated={summary['truncated_like']} "
            f"type_mismatch={summary['type_mismatch_only']} covered={summary['matched_covered']} "
            f"parse_errors={summary['parse_errors']}"
        )

    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify statements.json against llm_output JSON statements"
    )
    parser.add_argument("--paper-id", help="Verify a specific paper ID")
    parser.add_argument("--all", action="store_true", help="Verify all papers in data dir")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        required=True,
        help="Path to processed tree containing */<paper>/<paper>/<paper>/llm_output/*.json",
    )
    parser.add_argument("--report-name", default="verification_report.json")
    parser.add_argument("--lookahead", type=int, default=120)
    parser.add_argument(
        "--in-window-selection",
        choices=["earliest_acceptable", "best_composite"],
        default="earliest_acceptable",
        help=(
            "How to select among acceptable same-type matches in the in-window range. "
            "'earliest_acceptable' reduces cursor-jump cascades; "
            "'best_composite' keeps legacy behavior."
        ),
    )
    parser.add_argument(
        "--strictness",
        choices=["balanced", "strict", "lenient"],
        default="balanced",
    )
    parser.add_argument(
        "--accept-covered",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Treat covered matches as acceptable for overall pass/fail status.",
    )
    parser.add_argument(
        "--reorder-recovery",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable second-pass one-to-one recovery for unresolved missing statements.",
    )
    parser.add_argument("--min-composite", type=float, default=None)
    parser.add_argument("--min-token-set", type=float, default=None)
    parser.add_argument("--min-partial", type=float, default=None)
    parser.add_argument("--min-len-ratio", type=float, default=None)
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Error: data directory not found: {args.data_dir}")
        return 1
    if not args.processed_dir.exists():
        print(f"Error: processed directory not found: {args.processed_dir}")
        return 1

    if not args.paper_id and not args.all:
        parser.print_help()
        return 1

    cfg = get_threshold_config(
        strictness=args.strictness,
        min_composite=args.min_composite,
        min_token_set=args.min_token_set,
        min_partial=args.min_partial,
        min_len_ratio=args.min_len_ratio,
    )

    reports: list[dict[str, Any]] = []

    if args.paper_id:
        statements_path = find_statements_file(args.paper_id, args.data_dir)
        if statements_path is None:
            print(f"Error: statements.json not found for paper {args.paper_id}")
            return 1
        try:
            reports.append(
                verify_paper(
                    paper_id=args.paper_id,
                    statements_path=statements_path,
                    processed_dir=args.processed_dir,
                    cfg=cfg,
                    strictness=args.strictness,
                    lookahead=args.lookahead,
                    report_name=args.report_name,
                    in_window_selection=args.in_window_selection,
                    accept_covered=args.accept_covered,
                    reorder_recovery=args.reorder_recovery,
                )
            )
        except ParseabilityError as exc:
            first = exc.errors[0]
            print(
                "Error: found unparseable llm_output file(s). "
                "Run parse_json.py on this processed tree before verify.\n"
                f"First issue: {first['file']} -> {first['error']}"
            )
            return 1

    if args.all:
        statements_files = find_all_statements_files(args.data_dir)
        for statements_path in statements_files:
            paper_id = statements_path.parent.name
            try:
                reports.append(
                    verify_paper(
                        paper_id=paper_id,
                        statements_path=statements_path,
                        processed_dir=args.processed_dir,
                        cfg=cfg,
                        strictness=args.strictness,
                        lookahead=args.lookahead,
                        report_name=args.report_name,
                        in_window_selection=args.in_window_selection,
                        accept_covered=args.accept_covered,
                        reorder_recovery=args.reorder_recovery,
                    )
                )
            except ParseabilityError as exc:
                first = exc.errors[0]
                print(
                    "Error: found unparseable llm_output file(s). "
                    "Run parse_json.py on this processed tree before verify.\n"
                    f"First issue: {first['file']} -> {first['error']}"
                )
                return 1

    pass_count = sum(1 for r in reports if r["status"] == "pass")
    fail_count = sum(1 for r in reports if r["status"] == "fail")
    print(f"\nSummary: {pass_count} pass, {fail_count} fail, {len(reports)} total")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
