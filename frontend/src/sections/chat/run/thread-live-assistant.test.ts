import test from "node:test";
import assert from "node:assert/strict";

import type { ChatThreadRunChunkEventRead } from "@/lib/api-client/types.gen";
import {
  applyEphemeralChunk,
  createEphemeralAssistant,
} from "./thread-live-assistant";

type StreamChunk = ChatThreadRunChunkEventRead["chunk"];

function applyChunks(
  message: ReturnType<typeof createEphemeralAssistant>,
  chunks: readonly StreamChunk[],
) {
  let projected = message;
  for (const chunk of chunks) {
    projected = applyEphemeralChunk(projected, chunk);
  }
  return projected;
}

test("projects assistant metadata, text, and reasoning lifecycles", () => {
  let message = createEphemeralAssistant("assistant-live");
  assert.deepEqual(message, {
    id: "assistant-live",
    role: "assistant",
    metadata: {},
    parts: [],
  });

  message = applyEphemeralChunk(message, {
    type: "start",
    messageId: "assistant-live",
    messageMetadata: {
      backend_message_id: "assistant-live",
      citation_context: { current_pdf_document_id: "document-start" },
    },
  } satisfies StreamChunk);
  assert.deepEqual(message.metadata, {
    backend_message_id: "assistant-live",
    citation_context: { current_pdf_document_id: "document-start" },
  });

  message = applyEphemeralChunk(message, {
    type: "message-metadata",
    messageMetadata: {
      backend_message_id: "assistant-live",
      citation_context: { current_pdf_document_id: "document-final" },
    },
  } satisfies StreamChunk);
  message = applyEphemeralChunk(message, {
    type: "text-start",
    id: "text-1",
  } satisfies StreamChunk);
  assert.deepEqual(message.parts, [
    { type: "text", id: "text-1", text: "", state: "streaming" },
  ]);

  message = applyEphemeralChunk(message, {
    type: "text-delta",
    id: "text-1",
    delta: "The ",
  } satisfies StreamChunk);
  assert.deepEqual(message.parts, [
    { type: "text", id: "text-1", text: "The ", state: "streaming" },
  ]);

  message = applyEphemeralChunk(message, {
    type: "text-delta",
    id: "text-1",
    delta: "answer",
  } satisfies StreamChunk);
  assert.deepEqual(message.parts, [
    { type: "text", id: "text-1", text: "The answer", state: "streaming" },
  ]);

  message = applyEphemeralChunk(message, {
    type: "text-end",
    id: "text-1",
  } satisfies StreamChunk);
  message = applyEphemeralChunk(message, {
    type: "reasoning-start",
    id: "reasoning-1",
  } satisfies StreamChunk);
  assert.deepEqual(message.parts, [
    { type: "text", id: "text-1", text: "The answer", state: "done" },
    {
      type: "reasoning",
      id: "reasoning-1",
      text: "",
      state: "streaming",
    },
  ]);

  message = applyEphemeralChunk(message, {
    type: "reasoning-delta",
    id: "reasoning-1",
    delta: "Check the source.",
  } satisfies StreamChunk);
  assert.deepEqual(message.parts, [
    { type: "text", id: "text-1", text: "The answer", state: "done" },
    {
      type: "reasoning",
      id: "reasoning-1",
      text: "Check the source.",
      state: "streaming",
    },
  ]);

  message = applyEphemeralChunk(message, {
    type: "reasoning-end",
    id: "reasoning-1",
  } satisfies StreamChunk);

  assert.deepEqual(message, {
    id: "assistant-live",
    role: "assistant",
    metadata: {
      backend_message_id: "assistant-live",
      citation_context: { current_pdf_document_id: "document-final" },
    },
    parts: [
      { type: "text", id: "text-1", text: "The answer", state: "done" },
      {
        type: "reasoning",
        id: "reasoning-1",
        text: "Check the source.",
        state: "done",
      },
    ],
  });
});

test("projects tool output and source data without changing part order", () => {
  let message = applyChunks(createEphemeralAssistant("assistant-live"), [
    { type: "text-start", id: "text-1" },
    { type: "text-delta", id: "text-1", delta: "Answer" },
    { type: "text-end", id: "text-1" },
    { type: "start-step" },
    {
      type: "tool-input-available",
      toolCallId: "tool-1",
      toolName: "list_project_documents",
      input: {},
      title: "Listing documents",
    },
  ] satisfies readonly StreamChunk[]);

  assert.deepEqual(message.parts, [
    { type: "text", id: "text-1", text: "Answer", state: "done" },
    { type: "step-start" },
    {
      type: "tool-list_project_documents",
      toolCallId: "tool-1",
      state: "input-available",
      input: {},
      title: "Listing documents",
    },
  ]);

  message = applyChunks(message, [
    {
      type: "data-statement-search-source",
      id: "statement-source-1",
      transient: true,
      data: {
        toolCallId: "tool-statement",
        document_id: "document-1",
        document_title: "Topology Notes",
        statement_index: 2,
        name: "Theorem 2.1",
        targets: [
          {
            kind: "statement",
            label: "Theorem 2.1",
            page_indices: [3],
            line_regions: [],
            pdf_regions: [],
          },
        ],
      },
    },
    {
      type: "data-rag-sources",
      id: "rag-source-1",
      transient: false,
      data: {
        toolCallId: "tool-rag",
        sources: [
          {
            sourceId: "source-1",
            sourceRef: "source-ref-1",
            documentId: "document-1",
            documentRef: "D1",
            documentTitle: "Topology Notes",
            chunkId: "chunk-1",
            citationId: "citation-1",
            title: "Topology Notes",
            pageIndices: [3],
            markdownStartLine: 20,
            markdownEndLine: 24,
            line_regions: [],
            pdf_regions: [],
            snippet: "A compact space has a finite subcover.",
          },
        ],
      },
    },
    {
      type: "tool-output-available",
      toolCallId: "tool-1",
      output: [
        {
          id: "document-1",
          title: "Topology Notes",
          status: "fully_indexed",
        },
      ],
    },
  ] satisfies readonly StreamChunk[]);

  assert.deepEqual(message.parts, [
    { type: "text", id: "text-1", text: "Answer", state: "done" },
    { type: "step-start" },
    {
      type: "tool-list_project_documents",
      toolCallId: "tool-1",
      state: "output-available",
      input: {},
      title: "Listing documents",
      output: [
        {
          id: "document-1",
          title: "Topology Notes",
          status: "fully_indexed",
        },
      ],
    },
    {
      type: "data-statement-search-source",
      id: "statement-source-1",
      transient: true,
      data: {
        toolCallId: "tool-statement",
        document_id: "document-1",
        document_title: "Topology Notes",
        statement_index: 2,
        name: "Theorem 2.1",
        targets: [
          {
            kind: "statement",
            label: "Theorem 2.1",
            page_indices: [3],
            line_regions: [],
            pdf_regions: [],
          },
        ],
      },
    },
    {
      type: "data-rag-sources",
      id: "rag-source-1",
      transient: false,
      data: {
        toolCallId: "tool-rag",
        sources: [
          {
            sourceId: "source-1",
            sourceRef: "source-ref-1",
            documentId: "document-1",
            documentRef: "D1",
            documentTitle: "Topology Notes",
            chunkId: "chunk-1",
            citationId: "citation-1",
            title: "Topology Notes",
            pageIndices: [3],
            markdownStartLine: 20,
            markdownEndLine: 24,
            line_regions: [],
            pdf_regions: [],
            snippet: "A compact space has a finite subcover.",
          },
        ],
      },
    },
  ]);
});

test("ignores mismatched identities and projects a matching tool error", () => {
  const original = applyChunks(createEphemeralAssistant("assistant-live"), [
    {
      type: "tool-input-available",
      toolCallId: "tool-1",
      toolName: "statement_search",
      input: { query: "compactness" },
      title: "Searching statements",
    },
    { type: "text-start", id: "shared-id" },
    { type: "reasoning-start", id: "reasoning-1" },
  ] satisfies readonly StreamChunk[]);

  const mismatched = [
    {
      type: "start",
      messageId: "assistant-other",
      messageMetadata: { backend_message_id: "assistant-other" },
    },
    { type: "text-delta", id: "text-other", delta: "wrong text" },
    {
      type: "reasoning-delta",
      id: "shared-id",
      delta: "wrong part type",
    },
    {
      type: "tool-output-available",
      toolCallId: "tool-other",
      output: "wrong tool",
    },
  ] satisfies readonly StreamChunk[];

  let unchanged = original;
  for (const chunk of mismatched) {
    const next = applyEphemeralChunk(unchanged, chunk);
    assert.equal(next, unchanged);
    unchanged = next;
  }
  assert.deepEqual(unchanged, original);

  const failed = applyEphemeralChunk(unchanged, {
    type: "tool-output-error",
    toolCallId: "tool-1",
    errorText: "Statement search failed",
  } satisfies StreamChunk);
  assert.deepEqual(failed.parts, [
    {
      type: "tool-statement_search",
      toolCallId: "tool-1",
      state: "output-error",
      input: { query: "compactness" },
      title: "Searching statements",
      errorText: "Statement search failed",
    },
    { type: "text", id: "shared-id", text: "", state: "streaming" },
    {
      type: "reasoning",
      id: "reasoning-1",
      text: "",
      state: "streaming",
    },
  ]);
});
