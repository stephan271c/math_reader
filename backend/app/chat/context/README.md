# Chat Context

This package owns the typed facts and translations that turn admitted chat state
into durable metadata and compact model-visible context. It is the boundary
between project/PDF/selection state and the chat repository, prompt builder,
turn replay, streaming persistence, and LangGraph runtime.

The package does not admit HTTP requests, decide run/edit/regeneration behavior,
execute the agent, or expose history metadata to clients. Those responsibilities
belong to `app.chat.schemas`, `app.chat.runs`, `app.chat.agent`, and
`app.chat.public_metadata`. Document retrieval, alignment generation, and
statement resolution also remain in their owning document and index packages.

## Structure

- `current_pdf.py` and `page_context.py`: immutable current-document/page facts
  and resolution of a visible PDF page to an optional OCR markdown line window.
- `selection_types.py`: admitted immutable PDF selections, collection limits,
  and the strict V1 SQL JSON codec.
- `project_documents.py`, `project_document_context_types.py`, and
  `model_document_status.py`: bounded document manifests, snapshot-ledger
  diffs, durable added/changed events, and model-facing availability states.
- `rendering.py` and `mentioned_statements_context.py`: escaped, bounded text
  blocks for baseline manifests, reading positions, selections, document
  changes, and statement mentions.
- `turn_context_snapshot.py`: stable ordering of per-turn context blocks, the
  current V2 snapshot that freezes the same facts for replay, and decode-only V1
  compatibility for historical migrations.
- `types.py`: the persisted context baseline, trusted
  `PreparedPdfChatContext`, and its narrow LangGraph payload projection.
- `assistant_metadata.py` and `message_metadata_types.py`: canonical human and
  assistant message metadata, typed UI/tool parts, and storage codecs.
- `read_file_limits.py` and `metadata_coercion.py`: shared boundary constants
  and strict primitive checks.

`__init__.py` is intentionally not a facade. Consumers import the concrete
module that owns a contract.

## How it works

```text
admitted workspace, document, statement, and selection facts
    -> immutable context values
    -> baseline prompt + ordered per-turn context blocks
    -> durable baseline / turn snapshot / message metadata
    -> agent invocation, replay, history, and streaming consumers
```

`app.chat.runs.turn_context` assembles the facts for a turn. Baseline context is
rendered by `app.chat.agent.prompt`; per-turn blocks are built by
`build_turn_context_messages` and inserted before the human message by
`app.chat.agent.turn_input`. The same inputs are captured in a
`TurnContextSnapshot`. Regeneration reuses its frozen model-visible wording;
edits rebuild context from the stored facts after recomputing edit-owned facts.

Completed assistant streams use the builders in `assistant_metadata.py` before
`ChatRepository` serializes them. Public API projection happens later in
`app.chat.public_metadata`, so storage models here may retain private replay and
checkpoint facts that are not client-facing.

## Usage

Use domain values and their module-level constructors/codecs rather than
building storage dictionaries in consumers. Primary entry points include:

- `resolve_current_page_context` for aligned visible-page context;
- `project_documents_context_from_snapshots` and
  `project_document_context_diff` for prompt manifests and turn deltas;
- `build_turn_context_messages` and `snapshot_from_turn_context` for one turn;
- `project_pdf_chat_context` for the exact LangGraph runtime payload;
- `*_to_storage` / `*_from_storage` functions at SQL JSON boundaries.

Important upstream types come from `app.projects.snapshots`, `app.selection`,
and `app.statement_index`. Downstream users include chat runs, the agent prompt
and tools, `ChatRepository`, streaming persistence, and history projection.

## Key invariants

- Core admitted values are frozen; storage conversion owns UUID/string and
  tuple/list transformations and must not leak mutable aliases.
- Persisted shapes are explicit and versioned: selection V1, turn snapshot V2,
  baseline V4, human metadata V2, and assistant metadata V3. Canonical codecs
  decode strictly; assistant metadata rejects unknown top-level internal JSON.
- PDF page indexes are zero-based, while OCR markdown lines and `read_file`
  offsets are one-based. A page cannot exist without a document identity.
- Generated turn blocks have a stable order: added documents, changed
  documents, reading position, mentioned statements, then active selections.
- Model-facing manifests and selection auxiliaries are escaped and bounded;
  truncation is explicit, while admitted selection text itself is preserved.
- `PreparedPdfChatContext` contains the durable baseline, but
  `project_pdf_chat_context` exposes only project ID, current PDF metadata, and
  runtime override to LangGraph.
