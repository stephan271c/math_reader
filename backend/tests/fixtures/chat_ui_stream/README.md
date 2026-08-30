# Chat UI Stream Contract Fixtures

This directory contains byte-exact Server-Sent Events fixtures shared by the Python
chat backend and the TypeScript frontend. They prove that the backend's typed UI
Message Stream serializer produces wire data accepted by the pinned AI SDK parser,
including resumable delivery split at arbitrary byte boundaries.

These are generated contract fixtures, not illustrative transcripts. Chat generation,
retained-run lifecycle, and UI behavior are tested in their owning suites; this
directory records only the stable cross-language wire examples and shared route/header
facts needed by both sides.

## Structure

- `success.sse` is the complete happy-path sample: the canonical assistant message
  identity, balanced text and reasoning parts, one tool call, a typed RAG-source
  data part, and the terminal sentinel.
- `error.sse` captures the sanitized post-start failure shape. It contains an error
  chunk and `[DONE]`, with no successful `finish` chunk.
- `replayed-success.sse` is a compact replay case containing the multibyte character
  `π`. It verifies parsing when retained bytes are split inside UTF-8 and inside the
  terminal sentinel.
- `statement-annotations.sse` carries assistant text beginning with an emoji followed
  by resolved statement-mention annotations. It protects event ordering, nullable
  resolution fields, and UTF-16 offsets consumed by JavaScript.
- `tool-statement-annotations.sse` combines reasoning, two tool calls and results,
  durable data, final cited text, and terminal annotations. It proves the live and
  history message layouts share one meaningful part-index contract without steps.
- `contract.json` records the resume method/path, public stream header names and
  version, and byte offsets used to split tool, finalization, replay, and annotation
  fixture frames.
- `runtime-lifecycle.json` is the normalized first-turn route contract shared by
  the real Python lifecycle test and the frontend scenario servers: promotion,
  canonical revisions, observation order, retained cursors, and completion.

The backend owner is `app.chat.streaming.protocol`: typed chunk models are serialized
by `encode_ui_sse_chunk`, and `encode_ui_done` supplies the sentinel. The route and
header values come from `app.chat.routes` and `ui_message_stream_headers`.

## How it works

```text
Python typed stream chunks
    -> compact SSE bytes checked against these files
    -> optional byte splits from contract.json
    -> AI SDK DefaultChatTransport parser
    -> frontend UI message chunks and runtime state
```

`test_chat_cross_language_stream_protocol.py` reconstructs every fixture from the
Python models and requires exact byte equality. Frontend contract tests load the same
files directly, parse them with `DefaultChatTransport`, and assert chunk shapes,
metadata, citations, annotations, resume routing, and headers. Runtime tests also use
the success and annotation streams for submit, replay, and history-refresh behavior.

## Usage

Check the producer contract from `backend`:

```sh
source .venv/bin/activate
uv run pytest tests/app/chat/streaming/test_chat_cross_language_stream_protocol.py
```

Check the primary consumer contract from `frontend`:

```sh
pnpm test:unit:file:bounded -- src/lib/chat/ui-message-stream-contract.test.ts
```

## Key invariants

- Each event is one `data: <compact JSON>` frame followed by a blank line; every
  fixture ends exactly with `data: [DONE]\n\n`.
- Chunk fields use public camelCase aliases and omit absent optional fields. The
  statement-annotation payload deliberately retains required nullable fields.
- Part lifecycles and tool calls remain ordered and ID-correlated. Statement
  annotations appear after their text part ends and before finish.
- Split positions are byte offsets, not character indices. They intentionally cover
  tool and finalization frames, incomplete UTF-8 code points, a split annotation
  event name, and an incomplete `[DONE]` marker.
- `start.messageId` is the sole stable assistant reconciliation identity. Start
  metadata contains only optional presentation context, and custom tool data retains
  only its nested `data.toolCallId` consumer identity. Error streams terminate
  without claiming a successful finish.
- The resume path uses contract placeholder IDs, and the header names/version must
  match both backend route output and generated frontend route definitions.
