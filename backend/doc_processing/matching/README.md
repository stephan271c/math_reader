# Mathematical Text Matching

This package matches mathematical text across TeX, OCR Markdown, rendered PDF
text, and LLM payloads. It preserves source offsets, records normalization loss,
builds pair evidence, and owns definitive one-to-one statement assignment.

It does not decide layout, selection, repair, reference, or reconciliation
policy beyond its typed alignment policy. Consumers decide which representation
and evidence are admissible; this is not a mathematical-equivalence prover.

## Structure

- `normalization.py` defines two versioned profiles. `tokens.py` and
  `text_spans.py` provide offset-preserving windows, lookup, and span recovery.
- `content.py` prepares statement bodies and computes repetition-aware scores;
  `evidence.py` contains smaller score-free token edit facts.
- `command_evidence.py` classifies command conflicts; `statement_identity.py`
  combines matching facts into a stable, policy-free pair-evidence payload.
- `statement_alignment.py` applies typed admission gates and performs the
  definitive sparse assignment. It returns selected edges, explicit unlinked
  reasons, order disposition, and optional structural observations.
- `scoring.py` and `types.py` contain the separate RapidFuzz composite scorer
  used by legacy verification and non-definitive ranking consumers.
- The benchmark script and document provide read-only structural workloads for
  the supported sparse matcher.

The package `__init__.py` intentionally exposes no facade. Import the concrete
module whose representation or matching contract is required.

## How it works

There are two related but distinct flows:

```text
raw document text -> task-specific normalized tokens with raw spans
                  -> token/span candidates -> consumer-owned location policy

source and candidate statement bodies -> PreparedStatementContent
  -> StatementPairEvidence -> admission gates and sparse retrieval
  -> monotonic or bounded order-independent assignment
  -> one-to-one edges plus explicit no-link reasons
```

For trusted statement order, unique exact-safe edges form anchors and sparse
monotonic assignment operates inside the intervening gaps. Untrusted order, or
trusted input with crossing exact edges, uses connected order-independent
components. Oversized or equally optimal unordered components abstain rather
than choosing an arbitrary pairing.

## Usage

- Use `RenderedAlignmentTokens` for rendered PDF/OCR comparison and
  `StatementOffsetTokens` for locating discriminating statement content in
  Markdown. Neither profile is an exact statement identity key.
- Use `PreparedStatementContent.from_text()` and
  `collect_statement_pair_evidence()` for whole-statement comparison.
- Use `align_statements()` with stable row IDs, unique sequence indices, and an
  explicit `order_contract` for authoritative one-to-one assignment.
- Use `score_statements()` only when a caller explicitly needs the independent
  composite fuzzy ranking contract; it is not the definitive aligner's
  admission or assignment objective.

Production reconciliation is the primary alignment consumer. Extraction,
layout, selection, and OCR adapters reuse normalization and span primitives;
research tooling also consumes statement evidence and the composite scorer.

## Key invariants

- Token and character spans are zero-based, half-open ranges into the original
  raw string, even when normalization replaces, joins, or removes surface text.
- Normalization profiles are task-specific and versioned. Their warnings expose
  lossy structure and unknown commands; one profile's tokens must not silently
  substitute for another profile's policy.
- Exact-safe statement equality requires a non-empty normalized body, matching
  loss signatures, and no unknown commands. Normalized equality alone is not
  sufficient mathematical identity evidence.
- Whole-statement overlap preserves token multiplicity. Pair evidence records
  facts and command categories; admission and assignment policy are applied in
  a later step.
- Selected statement edges are one-to-one. Trusted-order results are strictly
  monotonic; crossing anchors do not silently weaken that contract and instead
  select the order-independent path.
- Unordered component node and edge limits are deterministic safety bounds.
  Ambiguous or oversized components produce named abstentions for all affected
  endpoints.
- Stable IDs and sequence indices are unique per side. Diagnostics, timing, and
  memory measurement may observe a run but must not change its authoritative
  edges or unlinked reasons.
- The retired dense statement matcher is neither a fallback nor a parity oracle.
  Performance evidence belongs in the benchmark document, not timing-sensitive
  unit assertions.
