# Statement Index

This package is the application-owned, database-backed projection of resolved
mathematical statements for one document. It turns rich statement-pipeline output
into a validated catalog of statement/proof text, accepted ranges, normalized names,
and document-local reference edges, then serves consumer-specific projections to
document APIs, chat, selection, retrieval, and RAG indexing.

Statement extraction, TeX/OCR reconciliation, reference resolution, and layout
matching belong to `doc_processing`. Pipeline lifecycle and source-revision fencing
belong to `app.document_pipeline`; project authorization and HTTP serialization stay
in their route/tool callers. This package begins at the app publication boundary.

## Structure

- `sanitization.py`, `contracts.py`, and `location_evidence.py`: admit rich
  construction inputs and reject malformed identity and location data before the
  compact publication projection is built.
- `builder.py`: derives product text, accepted Markdown ranges, normalized lookup
  labels, and validated forward references.
- `models.py` and `repository.py`: define SQLAlchemy rows and the mutation-only
  full-document replacement/deletion boundary used by publication transactions.
- `queries.py`: owns all statement read SQL and hydration into detached validated
  records or lean consumer-specific projections.
- `schemas.py`, `types.py`, and `context.py`: mechanically hydrate detached records
  and build full detail, model-facing search, source-highlight, retrieval, and chat
  metadata payloads.
- `name_search.py`: the named-statement search use case, combining queries with
  parsing, normalization, deterministic resolution, relationship validation, and
  fallback observability.
- `names.py`, `normalization.py`, `resolution.py`, and `mentions.py`: canonical
  display names, label/type normalization and identifier projection,
  deterministic name resolution, and prose mention parsing.

The package `__init__.py` intentionally exposes no facade. Import the narrow query,
name-search, repository, schema, or resolution contract from its defining module.

## How it works

```text
resolved statement-pipeline payload + canonical OCR Markdown
  -> AppResolvedStatements validation and field projection
  -> compact row drafts: accepted source spans, labels, references
  -> normalized ordered edge rows (incoming links are the inverse query)
  -> atomic full-document SQL replacement
  -> detached records and consumer-specific response projections
```

Normal publication enters through `DocumentPipelineStateService.store_statement_success`,
which claims the expected OCR revision before calling
`StatementIndexRepository.replace_for_document`. Replacing statements also invalidates
downstream RAG chunks in the same caller-owned transaction.

Reads flow through `StatementIndexQueries`; ORM statement rows stay confined to
the persistence/query implementation.
Document routes read individual records for preferred citation targets, the
statement-search tool resolves a named statement, chat resolves statement mentions
in current-PDF prose, retrieval adds lean relationship names to selected chunks, and
RAG planning reads source spans without exposing ORM objects.

## Usage

Pipeline code should construct `AppResolvedStatements` with
`from_pipeline_payload()` and publish through the document pipeline state service.
Tests and controlled storage callers may use `StatementIndexRepository` directly,
but the caller must commit or roll back the session.

Read callers construct `StatementIndexQueries` with their `AsyncSession`. Named
lookup callers use `StatementNameSearch`; it accepts document-local names such as
`Theorem 2.3` and is structured resolution, not semantic search for arbitrary prose.
Use `resolve_mentioned_statement_context()` when extracting bounded named-statement
mentions from chat text. Automatic prose linking accepts only a unique displayed
statement type and label, allowing case/whitespace differences, known type
abbreviations and plurals. It does not repair typos, use hidden system numbers or
declared lookup aliases, fall back to parent labels, scan generic untyped names,
or break duplicate-name ties. An exact displayed subpart can still link; a system
number can link only when it is the displayed label (no author label).

Explicit `[source:…]` citations resolve through their evidence references separately.
Deliberate statement search retains its forgiving lookup rules. Stored assistant
annotations are immutable history: this policy applies when new annotations are
created; it does not rewrite earlier answers.

Each model-facing statement match includes the document's virtual `file_path`.
When its accepted character span resolves in current OCR Markdown, the result
also includes a `start_line` starting at 1; pass both to `read_file` when more
surrounding context is useful. An unavailable position is omitted. The stored
filename remains a display reference, while `source_ref` identifies citation
evidence independently of the reading location.

## Key invariants

- Statement identity is `(document_id, statement_index)`. Indices are strict,
  non-boolean integers and every persisted relationship pointer must resolve within
  the same replacement set.
- The ordered edge table is the sole graph authority. `references` and `used_by` are
  outgoing and incoming queries over it; dangling targets are contract failures.
- Markdown offsets are zero-based half-open accepted spans. Statement and proof spans
  are independent; line/page geometry is resolved from current alignment at read time.
- OCR-origin statement text must equal its complete canonical OCR slice during
  construction. Origin and construction evidence are not published in statement rows.
- Author labels and system numbers retain bounded canonical display values, while
  structured normalized label rows support lookup. Deliberate name-search resolution
  is label-first, records fallback/ambiguity metadata, and uses the lowest statement
  index as the explicit duplicate tie-breaker.
- Query read models detach compact scalar rows and normalized labels/edges; they do
  not decode legacy statement location or geometry payloads.
- Repository mutation methods flush but do not commit. Full replacements and related RAG
  invalidation must remain inside the caller's source-fenced transaction.
