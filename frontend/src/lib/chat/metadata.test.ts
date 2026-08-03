import assert from "node:assert/strict";
import test from "node:test";

import type { ChatAssistantHistoryMessageRead } from "@/lib/api-client/types.gen";
import { publicUiPartsToPdfChatParts } from "@/lib/chat/metadata";

type PublicUiParts = ChatAssistantHistoryMessageRead["parts"];

const compactPublicParts = [
  { type: "step-start" },
  { type: "text", text: "Persisted text", state: "done" },
  { type: "reasoning", text: "Persisted reasoning", state: "done" },
  {
    type: "tool-list_project_documents",
    toolCallId: "list-input",
    state: "input-available",
    input: { summary: "Listing project documents" },
    title: "Listing documents",
  },
  {
    type: "tool-retrieve_project_context",
    toolCallId: "retrieve-output",
    state: "output-available",
    title: "Retrieved context",
  },
  {
    type: "tool-read_file",
    toolCallId: "read-error",
    state: "output-error",
    errorText: "Unable to read the document",
    title: "Reading document",
  },
  {
    type: "data-statement-search-source",
    id: "statement-output",
    data: {
      citationId: "doc-1:statement:4",
      documentId: "doc-1",
      title: "Notes",
      statementIndex: 4,
      name: "Lemma 4.4",
      target: { kind: "pdf", pageIndices: [2], regions: [] },
    },
  },
  {
    type: "data-rag-sources",
    id: "retrieve-output",
    data: {
      sources: [
        {
          citationId: "doc-1:chunk:chunk-1",
          sourceRef: "chunk-1",
          documentId: "doc-1",
          title: "Notes",
          chunkId: "chunk-1",
          target: { kind: "pdf", pageIndices: [2], regions: [] },
          snippet: null,
        },
      ],
    },
  },
  {
    type: "data-statement-mention-annotations",
    data: {
      occurrences: [
        {
          text_part_index: 1,
          start_utf16: 0,
          end_utf16: 9,
          overlap_group: null,
          statement_index: 4,
          statement_name: "Lemma 4.4",
        },
      ],
    },
  },
] as const;

test("compact public UI parts adapt without exposing tool payloads", () => {
  const adapted = publicUiPartsToPdfChatParts(
    compactPublicParts as unknown as PublicUiParts,
  );

  assert.deepEqual(adapted, [
    ...compactPublicParts.slice(0, 4),
    {
      type: "tool-retrieve_project_context",
      toolCallId: "retrieve-output",
      state: "output-available",
      input: { summary: "Retrieved context" },
      output: null,
      title: "Retrieved context",
    },
    {
      type: "tool-read_file",
      toolCallId: "read-error",
      state: "output-error",
      input: undefined,
      errorText: "Unable to read the document",
      title: "Reading document",
    },
    ...compactPublicParts.slice(6),
  ]);
});

test("malformed public content parts fail at the closed adapter boundary", () => {
  for (const uiParts of [
    [{ type: "text", text: "bad", state: "streaming" }],
    [{ type: "reasoning", text: "bad", state: "streaming" }],
    [{ type: "provider-private", text: "bad" }],
  ]) {
    assert.throws(
      () => publicUiPartsToPdfChatParts(uiParts as unknown as PublicUiParts),
      /Unhandled public chat UI part/,
    );
  }
});

test("pending public tool parts require a bounded display summary", () => {
  assert.throws(
    () =>
      publicUiPartsToPdfChatParts([
        {
          type: "tool-statement_search",
          toolCallId: "bad-input",
          state: "input-available",
          input: { query: "raw query" },
          title: "Searching statements",
        },
      ] as unknown as PublicUiParts),
    /missing its summary/,
  );
});
