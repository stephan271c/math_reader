# Statement alignment DP experiment

This experiment compares anchored banded semi-global alignment with the exact
Python reference DP. The reference recurrence remains the correctness oracle;
the unsafe anchored-band variants live in `benchmark_statement_alignment_dp.py`
and are not used by the runtime pipeline.

## Implemented exact and proof-specific optimizations

The production matcher now encodes normalized tokens as integers and runs the
unchanged weighted semi-global recurrence in a cached Numba kernel. A separate
long-proof fast path (128 or more query tokens) aligns the first and last 16
tokens, repeats with 24 tokens, and accepts the intervening span only when both
endpoint lengths agree, both ends have at least 50% exact support, and the span
is between 0.5x and 1.5x the query length. Every failed guard runs the complete
Numba matcher.

On 1,000 persisted GLM-5 windows from 19 papers, the Numba result matched the
original Python span and every supported pair in 1,000/1,000 cases. Warm DP
time fell from 42.92s to 0.58s (73.8x). The corpus contained 101 long-proof
windows; 97 used endpoint matching and four used full fallback. All 101 final
spans matched full DP, while alignment time fell from 0.409s to 0.076s (5.34x)
on top of the Numba improvement.

The same 1,000 selected spans were replayed through the deterministic
token-evidence recurrence. The Numba implementation preserved LCS length and
the exact insertion/deletion/substitution decomposition in 1,000/1,000 cases,
while warm evidence time fell from 14.25s to 0.13s (110.9x). On the archived
1612 replay, evidence time fell from 5.94s to 0.76s including cold compilation,
and the complete location stage fell from 13.93s to 8.59s.

Long-proof candidate recovery now stops at the first sufficiently strong tier:
complete exact, exact prefix/suffix boundaries, convergent fuzzy endpoints,
complete Numba alignment, then fragments. In the same 101 long-proof windows,
81 stopped at complete token exact, 18 stopped at exact boundaries, and two
required full alignment; none needed the fuzzy endpoint tier after the stronger
tiers ran first. On the 1612 replay this reduced proof candidate recovery from
1.86s to 1.10s, exact-fragment enumeration from 0.97s to 0.32s, evidence
computations from 972 to 743, and complete location from 8.59s to 7.97s while
preserving the statement-index and RAG oracle.

The archived `2012.40013v2` replay retained its complete statement-index and
RAG oracle after bypassing only its stale extraction-prompt run-key assertion.
Under `cProfile`, total replay time fell from 35.73s to 32.56s, statement/proof
location from 17.26s to 13.92s, proof candidate recovery from 5.47s to 3.27s,
and semi-global alignment from 3.62s to 0.63s including cold JIT compilation.
The replay attempted endpoint matching for 20 proof windows; 19 avoided full
alignment.

Reproduce the artifact comparison from `backend`:

```console
uv run python -m \
  doc_processing.research_pipeline.s06_analysis.benchmark_numba_proof_endpoints \
  --processed-data-root /path/to/math_reader/processed_data \
  --processed-output-root /path/to/math_reader/processed_output \
  --max-papers 100 \
  --max-cases 1000
```

## Corpus

The benchmark pairs persisted GLM-5 statement and proof text with its OCR split
Markdown. It recreates the rare-token windows used by statement recovery,
including the current overlap prefilter. Paper directories are sampled evenly
from the available artifact tree when `--max-papers` is supplied.

The largest completed sweep contained:

- 3,000 alignment windows
- 60 papers and 191 OCR/LLM parts
- 1,413 statement queries and 428 proof queries
- 521,940,646 exact-DP cells

## Variants and result

The banded timings below predate the compiled production matcher and are
retained as historical relaxation results, not as a current optimization
recommendation.

Strict bands around one rare-token occurrence were fast but unsafe. A window
can contain another occurrence that leads to the globally best alignment, and
valid enriched statements can drift well outside a narrow diagonal.

The best guarded variant does the following:

1. Align around every occurrence of the selected rare token with radii 4 and 8.
2. Require both radii to produce the same span and supported-pair traceback.
3. Require exact supported pairs for at least 95% of query tokens.
4. Fall back to exact DP otherwise.

| Corpus | Exact output agreement | Accept/reject agreement | Exact fallbacks | Exact DP | Guarded | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `2012.40015` (43 windows) | 43/43 | 43/43 | 20 | 1.48s | 0.85s | 1.73x |
| 1,000 windows | 1,000/1,000 | 1,000/1,000 | 429 | 44.03s | 9.52s | 4.63x |
| 3,000 windows | 3,000/3,000 | 3,000/3,000 | 1,161 | 137.54s | 31.56s | 4.36x |

On the archived `2012.40013v2` pipeline replay, an in-memory guarded-policy
injection preserved the complete statement-index and RAG oracle. Sixty of 91
alignments used the fast path. Under `cProfile`, semi-global alignment fell from
3.62s to 2.17s, statement location from 17.26s to 15.59s, and total replay time
from 35.73s to 33.72s.

These results are empirical, not a proof of equivalence. The 95% guard rejects
the difficult OCR/TeX-enrichment cases that make narrow bands unsafe, but a
strong competing local match could still theoretically converge inside both
bands while the exact optimum lies elsewhere. A production rollout should keep
the exact fallback, counters, and a kill switch.

An adversarial regression demonstrates that remaining risk concretely. A decoy
span containing the chosen anchor can match 38 of 40 query tokens, while a later
span matches 39 of 40 but substitutes that anchor. Both bands converge on the
decoy at exactly 95% supported-pair coverage, so the heuristic returns the
decoy while exact DP selects the later span. The guarded variant therefore must
not become the unconditional production default based only on the corpus sweep.

## Reproduce

From `backend`, with the virtual environment active:

```console
uv run python -m \
  doc_processing.research_pipeline.s06_analysis.benchmark_statement_alignment_dp \
  --processed-data-root /path/to/math_reader/processed_data \
  --processed-output-root /path/to/math_reader/processed_output \
  --max-papers 300 \
  --max-cases 3000 \
  --radii 4,8,16 \
  --variant-set guarded \
  --variant converged_bands_4_8_supported_95 \
  --repeats 1 \
  --output /tmp/statement-alignment-band-sweep.json \
  --quiet
```
