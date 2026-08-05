"""Compare exact Python/Numba DP and guarded long-proof endpoint alignment."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter

from doc_processing.extraction.statement_offsets import (
    StatementSemiGlobalAlignment,
    _converged_proof_endpoint_alignment,
    align_token_sequences_semi_global,
)
from doc_processing.matching.evidence import _ordered_match_and_edit_counts
from doc_processing.matching.tokens import find_token_sequence_matches

from .benchmark_statement_alignment_dp import AlignmentCase, load_alignment_cases
from .dp_reference import (
    align_token_sequences_semi_global_python_reference,
    ordered_match_and_edit_counts_python_reference,
)


def _span(
    alignment: StatementSemiGlobalAlignment | None,
) -> tuple[int, int] | None:
    if alignment is None:
        return None
    return alignment.token_start, alignment.token_end


def _long_proof_search_tier(case: AlignmentCase) -> str:
    if find_token_sequence_matches(case.candidate, case.query):
        return "full_exact"
    for token_count in (8, 6, 4, 3):
        prefixes = find_token_sequence_matches(
            case.candidate,
            case.query[:token_count],
        )
        suffixes = find_token_sequence_matches(
            case.candidate,
            case.query[-token_count:],
        )
        for prefix_start, prefix_end in prefixes:
            for suffix_start, suffix_end in suffixes:
                if (
                    suffix_start < prefix_end
                    or suffix_end - prefix_start > len(case.query) * 3 + 24
                ):
                    continue
                evidence = _ordered_match_and_edit_counts(
                    case.query,
                    case.candidate[prefix_start:suffix_end],
                )
                if evidence[0] >= max(
                    token_count * 2,
                    math.ceil(len(case.query) * 0.55),
                ):
                    return "boundary_exact"
    if _converged_proof_endpoint_alignment(case.query, case.candidate) is not None:
        return "fuzzy_endpoints"
    return "full_fallback"


def benchmark_numba_and_proof_endpoints(
    cases: list[AlignmentCase],
) -> dict[str, object]:
    """Return exact-equivalence and warm-kernel timing measurements."""

    align_token_sequences_semi_global(("warm",), ("warm",))

    started = perf_counter()
    python_results = [
        align_token_sequences_semi_global_python_reference(case.query, case.candidate)
        for case in cases
    ]
    python_seconds = perf_counter() - started

    started = perf_counter()
    numba_results = [
        align_token_sequences_semi_global(case.query, case.candidate) for case in cases
    ]
    numba_seconds = perf_counter() - started

    evidence_pairs = [
        (
            case.query,
            case.candidate[alignment.token_start : alignment.token_end],
        )
        for case, alignment in zip(cases, numba_results, strict=True)
        if alignment is not None
    ]
    _ordered_match_and_edit_counts(("warm",), ("warm",))
    started = perf_counter()
    python_evidence = [
        ordered_match_and_edit_counts_python_reference(source, candidate)
        for source, candidate in evidence_pairs
    ]
    python_evidence_seconds = perf_counter() - started
    started = perf_counter()
    numba_evidence = [
        _ordered_match_and_edit_counts(source, candidate)
        for source, candidate in evidence_pairs
    ]
    numba_evidence_seconds = perf_counter() - started

    proof_cases = [
        case for case in cases if case.source_kind == "proof" and len(case.query) >= 128
    ]
    proof_search_tiers = Counter(_long_proof_search_tier(case) for case in proof_cases)
    started = perf_counter()
    proof_exact = [
        align_token_sequences_semi_global(case.query, case.candidate)
        for case in proof_cases
    ]
    proof_exact_seconds = perf_counter() - started

    endpoint_fast_paths = 0
    started = perf_counter()
    proof_guarded: list[StatementSemiGlobalAlignment | None] = []
    for case in proof_cases:
        alignment = _converged_proof_endpoint_alignment(
            case.query,
            case.candidate,
        )
        if alignment is None:
            alignment = align_token_sequences_semi_global(
                case.query,
                case.candidate,
            )
        else:
            endpoint_fast_paths += 1
        proof_guarded.append(alignment)
    proof_guarded_seconds = perf_counter() - started

    return {
        "cases": len(cases),
        "numba_exact_matches": sum(
            python == numba
            for python, numba in zip(python_results, numba_results, strict=True)
        ),
        "python_seconds": python_seconds,
        "numba_seconds": numba_seconds,
        "numba_speedup": (python_seconds / numba_seconds if numba_seconds else None),
        "evidence_pairs": len(evidence_pairs),
        "numba_evidence_exact_matches": sum(
            python == numba
            for python, numba in zip(
                python_evidence,
                numba_evidence,
                strict=True,
            )
        ),
        "python_evidence_seconds": python_evidence_seconds,
        "numba_evidence_seconds": numba_evidence_seconds,
        "numba_evidence_speedup": (
            python_evidence_seconds / numba_evidence_seconds
            if numba_evidence_seconds
            else None
        ),
        "long_proof_cases": len(proof_cases),
        "proof_search_tiers": dict(sorted(proof_search_tiers.items())),
        "proof_endpoint_fast_paths": endpoint_fast_paths,
        "proof_full_fallbacks": len(proof_cases) - endpoint_fast_paths,
        "proof_span_matches": sum(
            _span(exact) == _span(guarded)
            for exact, guarded in zip(proof_exact, proof_guarded, strict=True)
        ),
        "proof_exact_seconds": proof_exact_seconds,
        "proof_guarded_seconds": proof_guarded_seconds,
        "proof_endpoint_speedup": (
            proof_exact_seconds / proof_guarded_seconds
            if proof_cases and proof_guarded_seconds
            else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-data-root", type=Path, required=True)
    parser.add_argument("--processed-output-root", type=Path, required=True)
    parser.add_argument("--model-directory", default="GLM-5")
    parser.add_argument("--max-papers", type=int, default=100)
    parser.add_argument("--max-cases", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases, corpus = load_alignment_cases(
        processed_data_root=args.processed_data_root,
        processed_output_root=args.processed_output_root,
        model_directory=args.model_directory,
        max_papers=args.max_papers,
        max_cases=args.max_cases,
    )
    payload = {
        "corpus": corpus,
        "benchmark": benchmark_numba_and_proof_endpoints(cases),
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{encoded}\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI.
    raise SystemExit(main())
