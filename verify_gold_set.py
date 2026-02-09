#!/usr/bin/env python3
"""
Verify gold statements (data/.../statements.json) against LLM output JSON files.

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
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from rapidfuzz import fuzz

# Constants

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
        "cov_min_composite": 84.0,
        "cov_min_token_set": 88.0,
        "cov_min_recall": 0.82,
    },
    "strict": {
        "min_composite": 84.0,
        "min_token_set": 78.0,
        "min_partial": 90.0,
        "min_len_ratio": 0.70,
        "cov_min_composite": 84.0,
        "cov_min_token_set": 88.0,
        "cov_min_recall": 0.82,
    },
    "lenient": {
        "min_composite": 72.0,
        "min_token_set": 64.0,
        "min_partial": 78.0,
        "min_len_ratio": 0.50,
        "cov_min_composite": 84.0,
        "cov_min_token_set": 88.0,
        "cov_min_recall": 0.82,
    },
}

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

# Compiled patterns

_RE = {
    "format_cmd": re.compile(
        r"\\(?:operatorname|mathrm|mathbf|mathit|text|textrm|mathbb|mathcal"
        r"|mathsf|mathtt|boldsymbol|bm|emph)\s*\{([^{}]*)\}"
    ),
    "begin_end": re.compile(r"\\(?:begin|end)\{[^}]+\}"),
    "part_number": re.compile(r"_part_(\d+)\.json$"),
    "spaced_letters": re.compile(r"\b(?:[a-zA-Z]\s+){2,}[a-zA-Z]\b"),
    "latex_comment": re.compile(r"(?<!\\)%.*$"),
    "latex_cite": re.compile(r"\\cite[a-zA-Z*]*\{[^}]*\}"),
    "bracket_cite": re.compile(r"\[(?:\s*\d+\s*(?:,\s*\d+\s*)*)\]"),
    "latex_ref": re.compile(
        r"\\(?:eqref|ref|label|thlabel|autoref|cref|Cref|pageref|vref)\{[^}]*\}"
    ),
    "leading_label": re.compile(
        r"^\s*(?:definition|notation|algorithm|example|remark|assumption|observation|"
        r"lemma|proposition|theorem|corollary|conjecture|claim|problem|exercise"
        r")\s+\d+(?:\.\d+)*(?:\s*\([^)]*\))?\.?\s*",
        re.IGNORECASE,
    ),
    "generic_cmd": re.compile(r"\\([a-zA-Z]+)\*?"),
}


@dataclass
class ThresholdConfig:
    # "strict" (full-match) thresholds
    min_composite: float
    min_token_set: float
    min_partial: float
    min_len_ratio: float
    # "coverage" tier thresholds
    cov_min_composite: float
    cov_min_token_set: float
    cov_min_recall: float

    @classmethod
    def from_preset(
        cls,
        strictness: str = "balanced",
        **overrides: float | None,
    ) -> ThresholdConfig:
        base = STRICTNESS_PRESETS[strictness].copy()
        for key, val in overrides.items():
            if val is not None:
                base[key] = val
        return cls(**base)


@dataclass
class MatchScores:
    token_set_ratio: float
    token_ratio: float
    partial_ratio: float
    composite: float
    len_ratio: float
    token_recall: float
    token_precision: float

    def as_dict(self, precision: int = 4) -> dict[str, float]:
        return {f.name: round(getattr(self, f.name), precision) for f in fields(self)}

    @staticmethod
    def perfect() -> MatchScores:
        return MatchScores(100.0, 100.0, 100.0, 100.0, 1.0, 1.0, 1.0)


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
    scores: MatchScores


def canonicalize_type(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    return TYPE_ALIASES.get(value, value)


def _replace_latex_command(match: re.Match[str]) -> str:
    token = LATEX_COMMAND_TOKEN_MAP.get(match.group(1), "")
    return f" {token} " if token else " "


def _join_spaced_letters(match: re.Match[str]) -> str:
    return match.group(0).replace(" ", "")


def _strip_comments_and_labels(text: str) -> str:
    text = "\n".join(_RE["latex_comment"].sub(" ", line) for line in text.splitlines())
    return _RE["leading_label"].sub("", text)


def _strip_citations_and_refs(text: str) -> str:
    for key in ("latex_cite", "bracket_cite", "latex_ref"):
        text = _RE[key].sub(" ", text)
    return text


def _strip_latex_delimiters(text: str) -> str:
    for old, new in [
        ("$$", " "),
        ("$", " "),
        ("\\(", " "),
        ("\\)", " "),
        ("\\[", " "),
        ("\\]", " "),
        ("\\left", " "),
        ("\\right", " "),
    ]:
        text = text.replace(old, new)
    text = _RE["begin_end"].sub(" ", text)
    return text


def _normalize_operators(text: str) -> str:
    return (
        text.replace(">=", " ge ")
        .replace("=>", " ge ")
        .replace("<=", " le ")
        .replace("=<", " le ")
    )


def _unwrap_format_commands(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = _RE["format_cmd"].sub(r" \1 ", text)
    return text


def _strip_remaining_latex(text: str) -> str:
    text = _RE["generic_cmd"].sub(_replace_latex_command, text)
    text = re.sub(r"\\[,;:!]", " ", text)
    text = re.sub(r"\\.", " ", text)
    text = text.replace("_", " ").replace("{", " ").replace("}", " ")
    return text


def normalize_statement_text(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _strip_comments_and_labels(s)
    s = _strip_citations_and_refs(s)
    s = s.lower().replace("\n", " ")
    s = _normalize_operators(s)
    s = _strip_latex_delimiters(s)
    s = _unwrap_format_commands(s)
    s = _strip_remaining_latex(s)
    s = _RE["spaced_letters"].sub(_join_spaced_letters, s)
    s = re.sub(r"[^a-z0-9_]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def score_statements(gold_norm: str, pred_norm: str) -> MatchScores:
    if not gold_norm and not pred_norm:
        return MatchScores.perfect()

    token_set_ratio = float(fuzz.token_set_ratio(gold_norm, pred_norm))
    token_ratio = float(fuzz.token_ratio(gold_norm, pred_norm))
    partial_ratio = float(fuzz.partial_ratio(gold_norm, pred_norm))
    len_ratio = (len(pred_norm) / len(gold_norm)) if gold_norm else 0.0

    gold_tokens = set(gold_norm.split())
    pred_tokens = set(pred_norm.split())
    overlap = len(gold_tokens & pred_tokens)

    return MatchScores(
        token_set_ratio=token_set_ratio,
        token_ratio=token_ratio,
        partial_ratio=partial_ratio,
        composite=0.50 * token_set_ratio + 0.25 * token_ratio + 0.25 * partial_ratio,
        len_ratio=len_ratio,
        token_recall=(overlap / len(gold_tokens)) if gold_tokens else 1.0,
        token_precision=(overlap / len(pred_tokens)) if pred_tokens else 1.0,
    )


def is_full_match(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    return (
        scores.composite >= cfg.min_composite
        and scores.token_set_ratio >= cfg.min_token_set
        and scores.partial_ratio >= cfg.min_partial
        and scores.len_ratio >= cfg.min_len_ratio
    )


def is_covered_match(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    return (
        scores.composite >= cfg.cov_min_composite
        and scores.token_set_ratio >= cfg.cov_min_token_set
        and scores.token_recall >= cfg.cov_min_recall
        and scores.len_ratio >= cfg.min_len_ratio
    )


def is_truncated_like(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    return scores.partial_ratio >= max(88.0, cfg.min_partial) and scores.len_ratio < cfg.min_len_ratio


def _get_part_number(path: Path) -> int:
    match = _RE["part_number"].search(path.name)
    return int(match.group(1)) if match else 10**9


def _iter_llm_json_files(llm_output_dir: Path) -> Iterable[Path]:
    return sorted(
        (
            path
            for path in llm_output_dir.glob("*.json")
            if not path.name.startswith("verification_report")
        ),
        key=lambda path: (_get_part_number(path), path.name),
    )


def find_statements_file(paper_id: str, data_dir: Path) -> Path | None:
    direct = data_dir / paper_id / "statements.json"
    if direct.exists():
        return direct
    matches = list(data_dir.rglob(f"{paper_id}/statements.json"))
    return matches[0] if matches else None


def find_all_statements_files(data_dir: Path) -> list[Path]:
    return sorted(path for path in data_dir.rglob("statements.json") if path.is_file())


def find_llm_output_dirs(paper_id: str, processed_dir: Path) -> list[Path]:
    return sorted(
        {
            path
            for pattern in (
                f"{paper_id}/{paper_id}/{paper_id}/llm_output",
                f"*/{paper_id}/{paper_id}/{paper_id}/llm_output",
            )
            for path in processed_dir.glob(pattern)
            if path.is_dir()
        }
    )


def load_gold_statements(path: Path) -> list[GoldStatement]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldStatement(
            index=idx,
            statement_type=canonicalize_type(item.get("type", "")),
            content_raw=(raw := str(item.get("content", ""))),
            content_norm=normalize_statement_text(raw),
            label=item.get("label"),
            line_number=item.get("line_number"),
        )
        for idx, item in enumerate(data.get("statements", []), start=1)
    ]


def load_candidates(llm_output_dirs: list[Path]) -> tuple[list[Candidate], list[dict[str, str]], int]:
    """Load and sort all candidates. Returns (candidates, parse_errors, file_count)."""
    parse_errors: list[dict[str, str]] = []
    candidates: list[Candidate] = []
    file_count = 0

    for llm_output_dir in llm_output_dirs:
        for json_path in _iter_llm_json_files(llm_output_dir):
            file_count += 1
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception as exc:
                parse_errors.append({"file": str(json_path), "error": f"invalid_json: {exc}"})
                continue

            response = payload.get("response")
            if not isinstance(response, list):
                parse_errors.append({"file": str(json_path), "error": "response_not_list"})
                continue

            part_number = _get_part_number(json_path)
            for idx, item in enumerate(response):
                if not isinstance(item, dict):
                    continue
                statement = item.get("statement")
                statement_type = item.get("type")
                if not isinstance(statement, str) or not isinstance(statement_type, str):
                    continue
                candidates.append(
                    Candidate(
                        global_index=0,
                        statement_type=canonicalize_type(statement_type),
                        statement_raw=statement,
                        statement_norm=normalize_statement_text(statement),
                        part_file=json_path.name,
                        part_number=part_number,
                        index_in_part=idx,
                    )
                )

    candidates.sort(key=lambda c: (c.part_number, c.part_file, c.index_in_part))
    for idx, candidate in enumerate(candidates):
        candidate.global_index = idx

    return candidates, parse_errors, file_count


class ParseabilityError(RuntimeError):
    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        super().__init__(f"Found {len(errors)} unparseable llm_output file(s)")


def select_candidate(
    gold: GoldStatement,
    candidates: list[Candidate],
    indices: Iterable[int],
    predicate: Callable[[Candidate], bool],
    cfg: ThresholdConfig,
    mode: Literal["best", "earliest"] = "best",
) -> tuple[ScoredCandidate | None, ScoredCandidate | None, ScoredCandidate | None]:
    """
    Scan indices for candidates matching predicate.

    Returns (best_any, best_strict, best_covered).
    - mode="best": keeps highest composite in each tier.
    - mode="earliest": returns the first strict hit immediately;
      keeps earliest covered as fallback.
    """
    best_any: ScoredCandidate | None = None
    best_strict: ScoredCandidate | None = None
    best_covered: ScoredCandidate | None = None

    for idx in indices:
        candidate = candidates[idx]
        if not predicate(candidate):
            continue

        scores = score_statements(gold.content_norm, candidate.statement_norm)
        scored = ScoredCandidate(index=idx, candidate=candidate, scores=scores)

        if best_any is None or scores.composite > best_any.scores.composite:
            best_any = scored

        if is_full_match(scores, cfg):
            if mode == "earliest":
                return best_any, scored, best_covered
            if best_strict is None or scores.composite > best_strict.scores.composite:
                best_strict = scored

        if is_covered_match(scores, cfg):
            if best_covered is None or (scores.composite > best_covered.scores.composite if mode == "best" else False):
                best_covered = scored

    return best_any, best_strict, best_covered


def _clip(text: str, size: int = 220) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= size else compact[: size - 3] + "..."


def _scored_to_report(scored: ScoredCandidate | None) -> dict[str, Any] | None:
    if scored is None:
        return None
    return {
        "part_file": scored.candidate.part_file,
        "part_number": scored.candidate.part_number,
        "index_in_part": scored.candidate.index_in_part,
        "global_index": scored.candidate.global_index,
        "type": scored.candidate.statement_type,
        "excerpt": _clip(scored.candidate.statement_raw),
        "metrics": scored.scores.as_dict(),
    }


def _classify_match(scored: ScoredCandidate | None, cfg: ThresholdConfig) -> str:
    if scored is None:
        return "none"
    if is_full_match(scored.scores, cfg):
        return "strict"
    if is_covered_match(scored.scores, cfg):
        return "coverage_tier"
    return "none"


def _match_one_statement(
    gold: GoldStatement,
    candidates: list[Candidate],
    cursor: int,
    total: int,
    lookahead: int,
    cfg: ThresholdConfig,
    selection_mode: Literal["earliest", "best"],
) -> tuple[dict[str, Any], int]:
    """Match a single gold statement. Returns (result_dict, new_cursor)."""
    window_end = min(total, cursor + max(1, lookahead))
    same_type: Callable[[Candidate], bool] = lambda c: c.statement_type == gold.statement_type
    cross_type: Callable[[Candidate], bool] = lambda c: c.statement_type != gold.statement_type

    # In-window search.
    best_window, strict_window, covered_window = select_candidate(
        gold,
        candidates,
        range(cursor, window_end),
        same_type,
        cfg,
        mode=selection_mode,
    )

    matched = strict_window or covered_window
    quality = "exact" if strict_window else ("covered" if covered_window else "none")
    recovered = False

    # Recovery beyond window.
    if matched is None:
        _, strict_far, covered_far = select_candidate(
            gold,
            candidates,
            range(window_end, total),
            same_type,
            cfg,
            mode="best",
        )
        if strict_far:
            matched, quality, recovered = strict_far, "exact", True
        elif covered_far:
            matched, quality, recovered = covered_far, "covered", True

    # Diagnostics.
    best_same_forward, _, _ = select_candidate(
        gold,
        candidates,
        range(cursor, total),
        same_type,
        cfg,
        mode="best",
    )
    best_cross_forward, cross_strict_forward, _ = select_candidate(
        gold,
        candidates,
        range(cursor, total),
        cross_type,
        cfg,
        mode="best",
    )

    if matched is not None:
        new_cursor = matched.index + 1
        result = "matched" if quality == "exact" else "covered"
        reason = (
            f"{'matched' if quality == 'exact' else 'covered'}"
            f"_{'in_later_part' if recovered else 'same_type'}"
        )
        best_for_report = matched
    else:
        new_cursor = cursor
        best_for_report = best_same_forward or best_window
        if best_for_report and is_truncated_like(best_for_report.scores, cfg):
            result, reason = "truncated_like", "high_partial_low_length_ratio"
        elif cross_strict_forward:
            result, reason = "type_mismatch", "cross_type_match_without_same_type_match"
        else:
            result, reason = "missing", "no_acceptable_same_type_match"
        quality = "none"

    coverage_metrics: dict[str, Any] | None = None
    if best_for_report:
        coverage_metrics = {
            "token_recall": round(best_for_report.scores.token_recall, 4),
            "token_precision": round(best_for_report.scores.token_precision, 4),
            "accepted_by": _classify_match(best_for_report, cfg),
        }

    entry = {
        "gold_index": gold.index,
        "gold_type": gold.statement_type,
        "gold_label": gold.label,
        "gold_line_number": gold.line_number,
        "gold_excerpt": _clip(gold.content_raw),
        "result": result,
        "reason": reason,
        "match_quality": quality,
        "coverage_metrics": coverage_metrics,
        "recovered_out_of_window": recovered,
        "best_same_type_candidate": _scored_to_report(best_for_report),
        "best_cross_type_candidate": _scored_to_report(best_cross_forward),
    }

    return entry, new_cursor


def _hopcroft_karp(adjacency: list[list[int]], right_n: int) -> list[int]:
    """Hopcroft-Karp maximum matching; returns left->right map (-1 = unmatched)."""
    left_n = len(adjacency)
    pair_left = [-1] * left_n
    pair_right = [-1] * right_n
    dist = [0] * left_n
    inf = 10**9

    def bfs() -> bool:
        queue: list[int] = []
        found = False
        for u in range(left_n):
            if pair_left[u] == -1:
                dist[u] = 0
                queue.append(u)
            else:
                dist[u] = inf

        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in adjacency[u]:
                w = pair_right[v]
                if w == -1:
                    found = True
                elif dist[w] == inf:
                    dist[w] = dist[u] + 1
                    queue.append(w)
        return found

    def dfs(u: int) -> bool:
        for v in adjacency[u]:
            w = pair_right[v]
            if w == -1 or (dist[w] == dist[u] + 1 and dfs(w)):
                pair_left[u] = v
                pair_right[v] = u
                return True
        dist[u] = inf
        return False

    while bfs():
        for u in range(left_n):
            if pair_left[u] == -1:
                dfs(u)

    return pair_left


def _reorder_recovery(
    results: list[dict[str, Any]],
    gold_statements: list[GoldStatement],
    candidates: list[Candidate],
    cfg: ThresholdConfig,
    used: set[int],
) -> None:
    """Second pass: bipartite matching for remaining missing statements."""
    missing_positions = [idx for idx, result in enumerate(results) if result["result"] == "missing"]
    if not missing_positions:
        return

    gold_by_index = {gold.index: gold for gold in gold_statements}
    available_candidates = [idx for idx in range(len(candidates)) if idx not in used]
    if not available_candidates:
        return

    local_of = {candidate_idx: local_idx for local_idx, candidate_idx in enumerate(available_candidates)}
    adjacency: list[list[int]] = []
    edge_data: list[dict[int, ScoredCandidate]] = []

    for position in missing_positions:
        gold = gold_by_index.get(results[position]["gold_index"])
        neighbors: list[int] = []
        edge_map: dict[int, ScoredCandidate] = {}

        if gold:
            for candidate_idx in available_candidates:
                candidate = candidates[candidate_idx]
                if candidate.statement_type != gold.statement_type:
                    continue
                scores = score_statements(gold.content_norm, candidate.statement_norm)
                if not is_full_match(scores, cfg):
                    continue
                local_idx = local_of[candidate_idx]
                neighbors.append(local_idx)
                edge_map[local_idx] = ScoredCandidate(
                    index=candidate_idx,
                    candidate=candidate,
                    scores=scores,
                )

        neighbors.sort()
        adjacency.append(neighbors)
        edge_data.append(edge_map)

    if not any(adjacency):
        return

    matching = _hopcroft_karp(adjacency, len(available_candidates))
    for left, right in enumerate(matching):
        if right == -1:
            continue
        scored = edge_data[left].get(right)
        if scored is None:
            continue

        position = missing_positions[left]
        used.add(scored.index)
        results[position].update(
            result="matched",
            reason="matched_second_pass_reorder",
            match_quality="exact",
            recovered_out_of_window=False,
            best_same_type_candidate=_scored_to_report(scored),
            coverage_metrics={
                "token_recall": round(scored.scores.token_recall, 4),
                "token_precision": round(scored.scores.token_precision, 4),
                "accepted_by": "strict",
            },
        )


def compare_paper(
    gold_statements: list[GoldStatement],
    candidates: list[Candidate],
    cfg: ThresholdConfig,
    lookahead: int,
    selection: Literal["earliest_acceptable", "best_composite"] = "earliest_acceptable",
    reorder_recovery: bool = False,
) -> list[dict[str, Any]]:
    mode: Literal["earliest", "best"] = "earliest" if selection == "earliest_acceptable" else "best"
    total = len(candidates)
    cursor = 0
    used: set[int] = set()
    results: list[dict[str, Any]] = []

    for gold in gold_statements:
        entry, new_cursor = _match_one_statement(
            gold,
            candidates,
            cursor,
            total,
            lookahead,
            cfg,
            mode,
        )
        if entry["result"] in ("matched", "covered"):
            scored_report = entry["best_same_type_candidate"]
            if scored_report:
                used.add(scored_report["global_index"])
            cursor = new_cursor
        results.append(entry)

    if reorder_recovery:
        _reorder_recovery(results, gold_statements, candidates, cfg, used)

    return results


def summarize_matches(matches: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {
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
    buckets = {
        "matched": ["matched_exact", "matched_full", "matched_total"],
        "covered": ["matched_covered", "matched_total"],
        "missing": ["missing"],
        "truncated_like": ["truncated_like"],
        "type_mismatch": ["type_mismatch_only"],
    }
    for item in matches:
        for key in buckets.get(item["result"], []):
            summary[key] += 1
    summary["unmatched_total"] = summary["gold_total"] - summary["matched_total"]
    return summary


def _resolve_report_path(
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    llm_output_dirs: list[Path],
    report_name: str,
) -> Path:
    if llm_output_dirs:
        return llm_output_dirs[0] / report_name

    bucket = statements_path.parent.parent.name
    output_dir = processed_dir / bucket / paper_id / paper_id / paper_id / "llm_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / report_name


def verify_paper(
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    cfg: ThresholdConfig,
    lookahead: int,
    report_name: str,
    selection: Literal["earliest_acceptable", "best_composite"] = "earliest_acceptable",
    strictness: str = "balanced",
    accept_covered: bool | None = None,
    reorder_recovery: bool | None = None,
) -> dict[str, Any]:
    accept_cov = (strictness == "lenient") if accept_covered is None else accept_covered
    do_reorder = (strictness == "lenient") if reorder_recovery is None else reorder_recovery

    gold = load_gold_statements(statements_path)
    llm_output_dirs = find_llm_output_dirs(paper_id, processed_dir)
    candidates, parse_errors, file_count = load_candidates(llm_output_dirs)

    if parse_errors:
        raise ParseabilityError(parse_errors)

    matches = compare_paper(
        gold,
        candidates,
        cfg,
        lookahead,
        selection=selection,
        reorder_recovery=do_reorder,
    )
    summary = summarize_matches(matches)
    summary.update(output_total=len(candidates), output_files=file_count, parse_errors=len(parse_errors))

    has_issues = summary["missing"] or summary["truncated_like"] or summary["type_mismatch_only"]
    status_strict = "fail" if (has_issues or (summary["matched_covered"] and not accept_cov)) else "pass"
    status_coverage = "fail" if has_issues else "pass"

    report: dict[str, Any] = {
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
                "min_composite": cfg.cov_min_composite,
                "min_token_set": cfg.cov_min_token_set,
                "min_token_recall": cfg.cov_min_recall,
                "min_len_ratio": cfg.min_len_ratio,
            },
            "lookahead": lookahead,
            "in_window_selection": selection,
            "strictness": strictness,
            "accept_covered": accept_cov,
            "reorder_recovery": do_reorder,
        },
        "parse_errors": parse_errors,
        "matches": matches,
    }

    report_path = _resolve_report_path(paper_id, statements_path, processed_dir, llm_output_dirs, report_name)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify statements.json against llm_output JSON statements")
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
    )
    parser.add_argument(
        "--strictness",
        choices=["balanced", "strict", "lenient"],
        default="balanced",
    )
    parser.add_argument("--accept-covered", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reorder-recovery", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--min-composite", type=float, default=None)
    parser.add_argument("--min-token-set", type=float, default=None)
    parser.add_argument("--min-partial", type=float, default=None)
    parser.add_argument("--min-len-ratio", type=float, default=None)
    return parser


def _collect_paper_ids(args: argparse.Namespace) -> list[tuple[str, Path]]:
    """Return (paper_id, statements_path) pairs to verify."""
    pairs: list[tuple[str, Path]] = []
    if args.paper_id:
        statements_path = find_statements_file(args.paper_id, args.data_dir)
        if statements_path is None:
            raise SystemExit(f"Error: statements.json not found for paper {args.paper_id}")
        pairs.append((args.paper_id, statements_path))

    if args.all:
        for statements_path in find_all_statements_files(args.data_dir):
            pairs.append((statements_path.parent.name, statements_path))

    return pairs


def main() -> int:
    args = _build_parser().parse_args()

    for directory, label in ((args.data_dir, "data"), (args.processed_dir, "processed")):
        if not directory.exists():
            print(f"Error: {label} directory not found: {directory}")
            return 1

    if not args.paper_id and not args.all:
        _build_parser().print_help()
        return 1

    cfg = ThresholdConfig.from_preset(
        args.strictness,
        min_composite=args.min_composite,
        min_token_set=args.min_token_set,
        min_partial=args.min_partial,
        min_len_ratio=args.min_len_ratio,
    )

    common_kwargs: dict[str, Any] = {
        "processed_dir": args.processed_dir,
        "cfg": cfg,
        "lookahead": args.lookahead,
        "report_name": args.report_name,
        "selection": args.in_window_selection,
        "strictness": args.strictness,
        "accept_covered": args.accept_covered,
        "reorder_recovery": args.reorder_recovery,
    }

    try:
        papers = _collect_paper_ids(args)
    except SystemExit as exc:
        print(exc)
        return 1

    reports: list[dict[str, Any]] = []
    for paper_id, statements_path in papers:
        try:
            reports.append(
                verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    **common_kwargs,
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

    passed = sum(report["status"] == "pass" for report in reports)
    print(f"\nSummary: {passed} pass, {len(reports) - passed} fail, {len(reports)} total")
    return 0 if passed == len(reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
