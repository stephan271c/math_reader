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
    input: { summary: "Query: compactness" },
    title: "Retrieved context",
  },
  {
    type: "tool-read_file",
    toolCallId: "read-error",
    state: "output-error",
    input: { summary: "Starting at line 1, up to 10 lines" },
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
      input: { summary: "Query: compactness" },
      output: null,
      title: "Retrieved context",
    },
    {
      type: "tool-read_file",
      toolCallId: "read-error",
      state: "output-error",
      input: { summary: "Starting at line 1, up to 10 lines" },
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
    /missing its display input summary/,
  );
});

test("completed public tool parts require their real display summary", () => {
  for (const state of ["output-available", "output-error"] as const) {
    assert.throws(
      () =>
        publicUiPartsToPdfChatParts([
          {
            type: "tool-statement_search",
            toolCallId: `missing-${state}`,
            state,
            ...(state === "output-error" ? { errorText: "Safe error" } : {}),
            title: "Searching statements",
          },
        ] as unknown as PublicUiParts),
      /missing its display input summary/,
    );
  }
});

test("completed request summaries and bounded result data survive history decode", () => {
  const adapted = publicUiPartsToPdfChatParts([
    {
      type: "tool-read_file",
      toolCallId: "read-current",
      state: "output-available",
      input: { summary: "Starting at line 20, up to 10 lines" },
      title: "Reading PDF markdown",
    },
    {
      type: "data-read-file-result",
      id: "read-current",
      data: {
        document_title: "Notes",
        show_document_label: false,
        requested_offset: 20,
        requested_limit: 10,
        start_line: 20,
        end_line: 29,
        total_lines: 30,
        preview: "00020 | Actual returned text",
      },
    },
    {
      type: "data-project-documents-result",
      id: "list-current",
      data: {
        document_count: 2,
        documents: [{ title: "Notes", status: "fully_indexed" }],
        omitted_count: 1,
        truncated: false,
      },
    },
  ] as unknown as PublicUiParts);

  assert.deepEqual(adapted, [
    {
      type: "tool-read_file",
      toolCallId: "read-current",
      state: "output-available",
      input: { summary: "Starting at line 20, up to 10 lines" },
      output: null,
      title: "Reading PDF markdown",
    },
    {
      type: "data-read-file-result",
      id: "read-current",
      data: {
        document_title: "Notes",
        show_document_label: false,
        requested_offset: 20,
        requested_limit: 10,
        start_line: 20,
        end_line: 29,
        total_lines: 30,
        preview: "00020 | Actual returned text",
      },
    },
    {
      type: "data-project-documents-result",
      id: "list-current",
      data: {
        document_count: 2,
        documents: [{ title: "Notes", status: "fully_indexed" }],
        omitted_count: 1,
        truncated: false,
      },
    },
  ]);
});

test("backend-valid non-BMP display text survives history adaptation", () => {
  const symbol = "𝛑";
  const title = symbol.repeat(160);
  const preview = symbol.repeat(800);
  const adapted = publicUiPartsToPdfChatParts([
    {
      type: "data-statement-search-source",
      id: "statement-unicode",
      data: {
        citationId: "doc-1:statement:1",
        documentId: "doc-1",
        title,
        statementIndex: 1,
        name: title,
        target: { kind: "pdf", pageIndices: [0], regions: [] },
        snippet: preview,
      },
    },
    {
      type: "data-rag-sources",
      id: "rag-unicode",
      data: {
        sources: [
          {
            citationId: "doc-1:chunk:chunk-1",
            sourceRef: "chunk-1",
            documentId: "doc-1",
            title,
            chunkId: "chunk-1",
            target: { kind: "pdf", pageIndices: [0], regions: [] },
            snippet: symbol.repeat(320),
          },
        ],
      },
    },
    {
      type: "data-read-file-result",
      id: "read-unicode",
      data: {
        document_title: title,
        show_document_label: false,
        requested_offset: 1,
        requested_limit: 1,
        start_line: 1,
        end_line: 1,
        total_lines: 1,
        preview,
      },
    },
  ] as unknown as PublicUiParts);

  assert.equal(adapted[0]?.type, "data-statement-search-source");
  assert.equal(adapted[1]?.type, "data-rag-sources");
  assert.equal(adapted[2]?.type, "data-read-file-result");
  if (adapted[0]?.type === "data-statement-search-source") {
    assert.equal(adapted[0].data.title, title);
    assert.equal(adapted[0].data.snippet, preview);
  }
  if (adapted[1]?.type === "data-rag-sources") {
    assert.equal(adapted[1].data.sources[0]?.snippet, symbol.repeat(320));
  }
  if (adapted[2]?.type === "data-read-file-result") {
    assert.equal(adapted[2].data.preview, preview);
  }
});

test("external-source history adaptation retains exact stored evidence", () => {
  const adapted = publicUiPartsToPdfChatParts([
    {
      type: "data-external-source-tool-result",
      id: "external-source-1",
      data: {
        result_kind: "fetch",
        source_statuses: [],
        entries: [
          {
            source: "wikipedia",
            article_id: "wikipedia:signed-article",
            upstream_source_key: "A/Zeta_widget_(fixture)",
            title: "Zeta widget (fixture)",
            canonical_url: "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
            section_label_or_tag: "Definition",
            exact_model_visible_text: "Exact historical Wikipedia text.",
            canonical_text: "Exact historical Wikipedia text.",
            result_kind: "fetch",
            renderer: null,
          },
        ],
      },
    },
  ] as unknown as PublicUiParts);

  assert.equal(adapted[0]?.type, "data-external-source-tool-result");
  if (adapted[0]?.type === "data-external-source-tool-result") {
    assert.equal(
      adapted[0].data.entries[0]?.exact_model_visible_text,
      "Exact historical Wikipedia text.",
    );
    assert.equal(
      adapted[0].data.entries[0]?.canonical_text,
      "Exact historical Wikipedia text.",
    );
    assert.equal(
      adapted[0].data.entries[0]?.canonical_url,
      "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
    );
  }
});
