import assert from "node:assert/strict";
import test from "node:test";

import type {
  ChatMessageRead,
  PublicChatMessageMetadata,
} from "@/lib/api-client/types.gen";
import {
  citationContext,
  messageSelections,
  persistedUiParts,
} from "@/lib/chat/metadata";

type PublicUiParts = NonNullable<PublicChatMessageMetadata["ui_parts"]>;

const publicUiParts: PublicUiParts = [
  { type: "step-start" },
  { type: "text", text: "Persisted text", state: "done" },
  { type: "reasoning", text: "Persisted reasoning", state: "done" },
  {
    type: "tool-list_project_documents",
    toolCallId: "list-input",
    state: "input-available",
    input: {},
    title: "Listing documents",
  },
  {
    type: "tool-list_project_documents",
    toolCallId: "list-output",
    state: "output-available",
    input: {},
    output: [{ id: "doc-1", title: "Notes", status: "fully_indexed" }],
    title: "Listing documents",
  },
  {
    type: "tool-list_project_documents",
    toolCallId: "list-error",
    state: "output-error",
    input: {},
    errorText: "List failed",
    title: "Listing documents",
  },
  {
    type: "tool-retrieve_project_context",
    toolCallId: "retrieve-input",
    state: "input-available",
    input: { query: "compactness", scope: "project", limit: 3 },
    title: "Retrieving context",
  },
  {
    type: "tool-retrieve_project_context",
    toolCallId: "retrieve-output",
    state: "output-available",
    input: { query: "compactness" },
    output: [],
    title: "Retrieving context",
  },
  {
    type: "tool-retrieve_project_context",
    toolCallId: "retrieve-error",
    state: "output-error",
    input: { query: "compactness", document_id: null },
    errorText: "Retrieve failed",
    title: "Retrieving context",
  },
  {
    type: "tool-read_file",
    toolCallId: "read-input",
    state: "input-available",
    input: { document_id: "doc-1", offset: 1, limit: 10 },
    title: "Reading PDF markdown",
  },
  {
    type: "tool-read_file",
    toolCallId: "read-output",
    state: "output-available",
    input: { document_id: "doc-1", offset: 1, limit: 10 },
    output: {
      document_id: "doc-1",
      title: "Notes",
      content_type: "ocr_markdown",
      line_numbering: "1-indexed",
      offset: 1,
      limit: 10,
      total_lines: 10,
      start_line: 1,
      end_line: 10,
      has_more: false,
      next_offset: null,
      truncated_by: null,
      text: "00001 | Notes",
    },
    title: "Reading PDF markdown",
  },
  {
    type: "tool-read_file",
    toolCallId: "read-error",
    state: "output-error",
    input: {},
    errorText: "Read failed",
    title: "Reading PDF markdown",
  },
  {
    type: "tool-statement_search",
    toolCallId: "statement-input",
    state: "input-available",
    input: { query: "Lemma 4.4" },
    title: "Using statement search",
  },
  {
    type: "tool-statement_search",
    toolCallId: "statement-output",
    state: "output-available",
    input: { query: "Lemma 4.4", document_id: null },
    output: null,
    title: "Using statement search",
  },
  {
    type: "tool-statement_search",
    toolCallId: "statement-error",
    state: "output-error",
    input: { query: "Lemma 4.4" },
    errorText: "Search failed",
    title: "Using statement search",
  },
  {
    type: "data-statement-search-source",
    id: "statement-output",
    data: {
      toolCallId: "statement-output",
      document_id: "doc-1",
      document_title: "Notes",
      statement_index: 4,
      name: "Lemma 4.4",
      targets: [
        {
          kind: "statement",
          label: "Highlight statement",
          page_indices: [2],
          line_regions: [],
          pdf_regions: [],
        },
      ],
    },
  },
  {
    type: "data-rag-sources",
    id: "retrieve-output",
    data: {
      toolCallId: "retrieve-output",
      sources: [
        {
          sourceId: "doc-1:chunk:chunk-1",
          sourceRef: "chunk-1",
          documentId: "doc-1",
          documentRef: "D1",
          documentTitle: "Notes",
          chunkId: "chunk-1",
          citationId: "doc-1:chunk:chunk-1",
          title: "Notes",
          pageIndices: [2],
          markdownStartLine: null,
          markdownEndLine: null,
          line_regions: [],
          pdf_regions: [],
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
          resolution: {
            method: "exact",
            matched_label_kind: "author_label",
            label_normalization_tier: "exact",
            canonical_type: "Lemma",
            matched_alias: "Lemma",
            type_edit_distance: 0,
            type_match_method: "exact",
            candidate_count: 1,
            tied_candidate_count: 1,
            ambiguous: false,
            tie_breaker: "none",
            alternatives: [],
          },
        },
      ],
    },
  },
];

function chatMessage(
  role: ChatMessageRead["role"],
  metadata: PublicChatMessageMetadata | null,
): ChatMessageRead {
  return {
    id: "message-1",
    thread_id: "thread-1",
    role,
    content: "",
    metadata_json: metadata,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };
}

test("generated public UI part variants adapt one-for-one without reparsing", () => {
  const message = chatMessage("ai", { ui_parts: publicUiParts });

  assert.deepEqual(persistedUiParts(message), publicUiParts);
  assert.deepEqual(
    persistedUiParts(message).map((part) =>
      "state" in part ? `${part.type}:${part.state}` : part.type,
    ),
    publicUiParts.map((part) =>
      "state" in part ? `${part.type}:${part.state}` : part.type,
    ),
  );
});

test("generated selections are consumed directly only for human messages", () => {
  const selections = [
    {
      document_id: "doc-1",
      document_title: "Notes",
      pages: [
        {
          page_index: 2,
          rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
        },
      ],
      text: "Selected theorem",
    },
  ];
  const human = chatMessage("human", { selections });

  assert.equal(messageSelections(human), selections);
  assert.equal(messageSelections(chatMessage("ai", { selections })), undefined);
});

test("citation context keeps the existing assistant metadata representation", () => {
  assert.deepEqual(
    citationContext(
      chatMessage("ai", {
        citation_context: { current_pdf_document_id: " doc-1 " },
      }),
    ),
    { current_pdf_document_id: "doc-1" },
  );
  assert.equal(
    citationContext(
      chatMessage("ai", {
        citation_context: { current_pdf_document_id: null },
      }),
    ),
    undefined,
  );
});

test("malformed public content parts fail at the closed adapter boundary", () => {
  for (const ui_parts of [
    [{ type: "text", text: "bad", state: "streaming" }],
    [{ type: "reasoning", text: "bad", state: "streaming" }],
    [{ type: "provider-private", text: "bad" }],
  ]) {
    const malformed = chatMessage("ai", {
      ui_parts,
    } as unknown as PublicChatMessageMetadata);
    assert.throws(
      () => persistedUiParts(malformed),
      /Unhandled public chat UI part/,
    );
  }
});
