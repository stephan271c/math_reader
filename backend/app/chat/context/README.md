# Chat Context

This package owns the typed facts and translations that turn admitted chat state
into compact product metadata and model-visible context. It is the boundary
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
  runtime construction facts, and the compact product-attachment codec.
- `chat_annotation_types.py`: immutable user quotations/comments, source message
  identities, and rendered text locators for the previous assistant response.
- `project_documents.py`, `project_document_context_types.py`, and
  `model_document_status.py`: bounded document manifests, checkpoint-relative
  diffs, generated context events, and internal availability states.
- `rendering.py` and `mentioned_statements_context.py`: escaped, bounded text
  blocks for baseline manifests, reading positions, selections, document
  changes, and statement mentions.
- `turn_context_snapshot.py`: stable ordering of generated per-turn context
  blocks and strict decoding for the current runtime contract.
- `types.py`: the invocation-owned context baseline, trusted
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
    -> checkpoint messages + compact product message metadata
    -> agent invocation, history, and streaming consumers
```

`app.chat.runs.turn_context` assembles the facts for a turn. Baseline context is
rendered by `app.chat.agent.prompt`; per-turn blocks are built by
`build_turn_context_messages` and inserted before the human message by
`app.chat.agent.turn_input`. LangGraph checkpoints retain those messages.
Regeneration and edit recover the exact turn input from checkpoint ancestry.

Completed assistant streams use the builders in `assistant_metadata.py` before
`ChatRepository` serializes them. Public API projection happens later in
`app.chat.public_metadata`; SQL metadata retains the same meaningful ordered
display parts assembled by the live stream, compact human attachments, and one
checkpoint id that is not client-facing.

## Usage

Use domain values and their module-level constructors/codecs rather than
building storage dictionaries in consumers. Primary entry points include:

- `resolve_current_page_context` for aligned visible-page context;
- `project_documents_context_from_snapshots` and
  `project_document_context_diff` for prompt manifests and turn deltas;
- `build_turn_context_messages` for a new turn;
- `project_pdf_chat_context` for the exact LangGraph runtime payload;
- `*_to_storage` / `*_from_storage` functions at SQL JSON boundaries.

Important upstream types come from `app.projects.snapshots`, `app.selection`,
and `app.statement_index`. Downstream users include chat runs, the agent prompt
and tools, `ChatRepository`, streaming persistence, and history projection.

## Key invariants

- Context accounting uses the checkpoint's native summary event plus recent
  messages, rather than counting the full retained raw log. The event and
  internal history files survive reloads and independent conversation forks.
- Core admitted values are frozen; storage conversion owns UUID/string and
  tuple/list transformations and must not leak mutable aliases.
- Persisted message shapes are compact current-baseline contracts. Canonical codecs
  decode strictly; assistant metadata rejects unknown fields.
- PDF page indexes and `read_file` offsets are zero-based; OCR Markdown line
  numbers remain one-based. A page cannot exist without a document identity.
- Generated turn blocks have a stable order: added documents, changed
  documents, reading position, mentioned statements, active selections, and chat
  annotations. Attachment quotation/comment fields escape structural delimiters
  while preserving their literal contents without trimming or truncation.
- Chat locators use the canonical assistant part index and UTF-16 offsets into
  selectable rendered text. Browser range reconstruction owns that mapping;
  new-submit admission authorizes the latest thread response and its text part.
  Replay uses the admitted snapshots. Forks remap source message IDs in both SQL
  metadata and checkpoint context while leaving quotation/comment text intact.
- Human metadata omits empty categories and is null when both are empty. PDF
  storage retains the compact four-field shape when original/resolved text match
  and the comment is null; otherwise it adds `resolved_text` and `comment` to the
  exact compact object. `selected_text` always stores the original quotation.
- Model-facing PDF attachment blocks expose only the canonical aligned Markdown
  as `<selected_text>`. The original viewer quotation remains UI/history metadata
  and is never emitted as a second `<resolved_text>` model field.
- Attachment-only humans retain empty canonical text. Provider projection fills
  their model-visible human body with the actual submitted attachment blocks,
  satisfying providers that reject empty user messages; accounting observes the
  same projection. Edits preserve attachments and validate resulting nonemptiness
  against canonical metadata, never current client drafts.
- Model-facing manifests contain document IDs, display titles, stable `.md`
  virtual `file_path` values, exact filename references with `source="project"`, and the current-document
  flag without lifecycle status or tool tutorials. Manifests and selection
  auxiliaries are escaped and bounded; truncation is explicit, while admitted
  selection text itself is preserved.
- Initial/current PDF positions, document changes, and mentioned statements carry
  the same stored filename reference and virtual file path. An aligned reading
  position also supplies its zero-based starting `offset`, so an already-open
  document can be read directly. A filename is distinct from the mutable display title and from
  an evidence `source_ref` used in citation markers.
- Source reads use current content; OCR updates can move continuation positions.
  The current metadata codecs require filenames directly, with no old-message
  conversion or document alias lookup.
- `PreparedPdfChatContext` contains an invocation-owned baseline, but
  `project_pdf_chat_context` exposes only project ID, current PDF metadata, and
  runtime override to LangGraph.
