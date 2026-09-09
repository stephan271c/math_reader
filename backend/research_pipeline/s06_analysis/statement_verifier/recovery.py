"""Recovery pass for strict matches displaced by extraction order."""

from __future__ import annotations

from dataclasses import replace

from doc_processing.matching.scoring import CompositeWeights

from .match_status import is_full_match
from .report import build_coverage_metrics, scored_to_candidate_report
from .scoring import score_candidate
from .types import MatchResult, ScoredCandidate, ThresholdConfig


def hopcroft_karp(adjacency: list[list[int]], right_n: int) -> list[int]:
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


def reorder_recovery(
    results: list[MatchResult],
    gold_statements: list,
    candidates: list,
    cfg: ThresholdConfig,
    used: set[int],
    by_type: dict[str, list[int]],
    *,
    composite_weights: CompositeWeights | None = None,
) -> list[MatchResult]:
    """Recover missing statements with unused same-type strict candidates.

    This pass does not create coverage-tier matches. It assumes the ordered
    scan has already claimed reliable candidates and only repairs residual
    strict matches that were stranded by local ordering mistakes.
    """
    updated_results = list(results)
    missing_positions = [
        idx for idx, result in enumerate(results) if result.result == "missing"
    ]
    if not missing_positions:
        return updated_results

    gold_by_index = {gold.index: gold for gold in gold_statements}
    available_candidates = [idx for idx in range(len(candidates)) if idx not in used]
    if not available_candidates:
        return updated_results

    local_of = {
        candidate_idx: local_idx
        for local_idx, candidate_idx in enumerate(available_candidates)
    }
    adjacency: list[list[int]] = []
    edge_data: list[dict[int, ScoredCandidate]] = []

    for position in missing_positions:
        gold = gold_by_index.get(results[position].gold_index)
        neighbors: list[int] = []
        edge_map: dict[int, ScoredCandidate] = {}

        if gold:
            for candidate_idx in by_type.get(gold.statement_type, []):
                if candidate_idx in used:
                    continue
                local_idx = local_of.get(candidate_idx)
                if local_idx is None:
                    continue

                candidate = candidates[candidate_idx]
                scores = (
                    score_candidate(gold, candidate)
                    if composite_weights is None
                    else score_candidate(
                        gold, candidate, composite_weights=composite_weights
                    )
                )
                if not is_full_match(scores, cfg):
                    continue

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
        return updated_results

    matching = hopcroft_karp(adjacency, len(available_candidates))
    for left, right in enumerate(matching):
        if right == -1:
            continue

        scored = edge_data[left].get(right)
        if scored is None:
            continue

        position = missing_positions[left]
        used.add(scored.index)

        updated_results[position] = replace(
            results[position],
            result="matched",
            reason="matched_second_pass_reorder",
            match_quality="exact",
            recovered_out_of_window=False,
            reference_candidate=scored_to_candidate_report(scored),
            best_same_type_candidate=scored_to_candidate_report(scored),
            coverage_metrics=build_coverage_metrics(scored, cfg),
        )

    return updated_results
