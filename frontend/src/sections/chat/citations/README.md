# Chat Citations

This directory turns source metadata attached to assistant messages into the
stable targets and presentation data used by chat citations. It owns payload
validation, target normalization and lookup, Markdown annotation, source-row
labels, and lazy statement-target hydration.

The surrounding chat UI owns message rendering and click handling, while the
PDF viewer owns document navigation and highlight display. Retrieval and
statement-resolution services remain responsible for producing the source and
mention metadata consumed here.

## Structure

- `contracts.ts` validates RAG sources, statement-search sources, mention
  annotations, and PDF/line regions at untrusted-data boundaries.
- `targets.ts` defines chunk, read-line, and statement citation targets and adapts
  typed message parts or compact statement citation-target responses into them.
- `citation-index.ts` deduplicates targets and provides lookup by canonical ID,
  source reference, or an unambiguous chunk ID.
- `projection.ts` is the main message-level pipeline. It combines source parts
  and statement mentions into annotated text, citation targets, fallback source
  buttons, and tool-call highlight targets.
- `markdown.ts` exposes citation-aware Markdown annotation and preserves the
  `citation:` URL scheme for `react-markdown`; `markdown-internal.ts` contains
  projection bookkeeping and text-operation rules.
- `labels.ts` creates document-aware link text and compact fallback source-row
  labels, including disambiguation across documents.
- `use-assistant-citations.ts` is the React entry point for projecting an
  assistant message, with a reduced path while streaming or when an incomplete
  response has current-document context but no statement annotations.
- `statement-citation-target-hydration.ts` fetches only statement identity and
  preferred navigation geometry when a mention has no location data.
- `citation-button.tsx` is the shared visual control used for inline citations
  and source-row citations. Document previews use the shared 500 ms hover delay
  and render the target's snippet as Markdown. Read-line sources retain the exact
  cited Markdown; older messages use their saved tool preview.

Tests live beside these modules. `test-fixtures.ts` supplies representative
chunk and statement targets for this directory and sibling chat tests.

## How it works

1. Assistant `data-rag-sources`, `data-statement-search-source`, and exact-range
   sources nested in `data-read-file-result` parts are normalized into citation
   targets. Completed messages may also contribute statement targets from
   server-provided mention annotations.
2. `CitationIndex` establishes target order, stable lookup, document labels,
   and duplicate handling.
3. Explicit `[source:...]` or `[citation:...]` tokens are resolved into
   `citation:` Markdown links. Eligible statement mentions receive automatic
   citation markers without modifying existing links, code, or math spans.
4. The projection reports uncited chunk sources as a `Sources` or
   `Other sources` row and groups statement-search highlights by tool-call ID.
5. The assistant message renderer turns the links and rows into
   `CitationButton`s. A click may hydrate a location-less statement target,
   then passes its document, pages, and regions to the PDF viewer.

While a response is streaming—or after an incomplete/stopped response that has
current-document context but no statement annotations—the reduced projection
uses only typed source parts. It does not parse accumulated Markdown or create
automatic statement-mention citations.

## Usage

Chat rendering should call `useAssistantCitations(message, isRunning)` and use
the returned arrays by message-part index. `AssistantMessageContent` is the
primary consumer: it gives annotated Markdown and targets to `MarkdownText`,
renders the fallback source row, and forwards tool-call highlight targets to
tool result components.

Code that already has raw Markdown and normalized targets can use
`annotateMarkdownWithCitations`. Use adapters from `targets.ts` rather than
constructing payload-derived targets ad hoc, and use the hydration hook only at
the interaction boundary where the API URL and React Query client are present.

There is no barrel export; import the narrow module that owns the required
contract, transformation, or component.

## Key invariants

- Citation target IDs are the deduplication and selection identity. Statement
  mention targets use `<documentId>:statement:<statementIndex>`; source
  artifacts carry one canonical `citationId`.
- A bare source reference resolves only when it identifies exactly one target.
  Duplicate source refs or chunk IDs remain unresolved rather than selecting an
  arbitrary document.
- Explicit source tokens are replaced only when every reference in the token
  resolves. Unresolved or partially resolved tokens remain unchanged.
- A message using the full settled projection with a current statement document
  requires exactly one statement-mention annotation part; annotations without
  that document context are invalid. Incomplete messages without annotations
  use the reduced projection instead.
- Transport geometry is one list of drawable `{page_index, rect}` regions.
  Page indexes are derived from that list after decoding; storage and alignment
  identities never enter the browser contract.
- Targets with existing pages or drawable regions are already hydrated; only
  location-less statement targets trigger the compact citation-target query.
