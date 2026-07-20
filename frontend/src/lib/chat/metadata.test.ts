import test from "node:test";
import assert from "node:assert/strict";

import type { ChatMessageRead } from "@/lib/api-client/types.gen";
import {
  decodeCitationContext,
  decodeMessageSelections,
  decodePersistedUiParts,
} from "@/lib/chat/metadata";
import type { RetrievalResult } from "@/lib/chat/types";

function chatMessage(
  metadata_json: unknown,
  role: ChatMessageRead["role"] = "ai",
): ChatMessageRead {
  return {
    id: "message-1",
    thread_id: "thread-1",
    role,
    content: "",
    metadata_json: metadata_json as ChatMessageRead["metadata_json"],
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };
}

const validRagPart = {
  type: "data-rag-sources",
  id: "call-rag",
  data: {
    toolCallId: "call-rag",
    sources: [
      {
        sourceId: "doc-1:chunk:chunk_001",
        sourceRef: "chunk_001",
        documentId: "doc-1",
        documentRef: "D1",
        documentTitle: "Alpha Notes",
        chunkId: "chunk_001",
        citationId: "doc-1:chunk:chunk_001",
        title: "Alpha Notes",
        pageIndices: [0],
        line_regions: [],
        pdf_regions: [],
      },
    ],
  },
};

const validStatementPart = {
  type: "data-statement-search-source",
  id: "call-statement",
  data: {
    toolCallId: "call-statement",
    document_id: "doc-1",
    document_title: "Alpha Notes",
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
};

const validRetrieveOutput = {
  document_id: "doc-1",
  document_title: "Topology Notes",
  document_ref: "D1",
  chunk_id: "chunk_012",
  source_ref: "chunk_012",
  citation_id: "doc-1:chunk:chunk_012",
  score: 0.91,
  text: "Every open cover admits a finite subcover.",
  markdown_location: {
    start_line: 40,
    end_line: 48,
    start_offset: 12,
    end_offset: 240,
  },
  statements: [
    {
      name: "Theorem 2.1",
      statement_type: "theorem",
      author_label: null,
      system_number: "2.1",
      statement: "Every compact space has the finite subcover property.",
      proof:
        "Let U be an open cover. By compactness, choose a finite subcover.",
      reference_names: ["Definition 2.0"],
      used_by_names: ["Corollary 2.2"],
      markdown_location: {
        start_line: 41,
        end_line: 42,
      },
      proof_markdown_location: {
        start_line: 43,
        end_line: 47,
        start_offset: 96,
        end_offset: 220,
      },
    },
  ],
};

const validReadFileOutput = {
  document_id: "doc-1",
  title: "Topology Notes",
  content_type: "ocr_markdown",
  line_numbering: "1-indexed",
  offset: 1,
  limit: 120,
  total_lines: 240,
  start_line: 1,
  end_line: 120,
  has_more: true,
  next_offset: 121,
  truncated_by: null,
  text: "# Topology Notes\n\nEvery compact space...",
};

const validStatementSearchOutput = {
  document_id: "doc-1",
  document_title: "Topology Notes",
  name: "Theorem 2.1",
  statement: "Every compact space has the finite subcover property.",
  proof: null,
  markdown_location: {
    start_line: 41,
    end_line: 42,
    start_offset: 12,
    end_offset: 86,
  },
  proof_markdown_location: {
    start_line: null,
    end_line: null,
    start_offset: null,
    end_offset: null,
  },
  equations: [],
  references: ["Definition 2.0"],
  used_by: ["Corollary 2.2"],
};

const validToolPartCases = [
  {
    type: "tool-list_project_documents",
    title: "Listing documents",
    input: {},
    output: [
      {
        id: "doc-1",
        title: "Topology Notes",
        status: "fully_indexed",
      },
    ],
  },
  {
    type: "tool-retrieve_project_context",
    title: "Retrieving context",
    input: {
      query: "compactness proof",
      scope: "project",
      document_id: null,
      limit: 3,
    },
    output: [validRetrieveOutput],
  },
  {
    type: "tool-read_file",
    title: "Reading PDF markdown",
    input: { document_id: "doc-1", offset: 1, limit: 120 },
    output: validReadFileOutput,
  },
  {
    type: "tool-statement_search",
    title: "Using statement search",
    input: { query: "compactness", document_id: "doc-1" },
    output: validStatementSearchOutput,
  },
] as const;

test("decodePersistedUiParts decodes exact persisted ui part shapes", () => {
  const parts = decodePersistedUiParts(
    chatMessage({
      ui_parts: [
        { type: "step-start" },
        {
          type: "tool-list_project_documents",
          toolCallId: "call-list",
          state: "output-available",
          input: {},
          output: [],
          title: "Listing documents",
        },
        validStatementPart,
        validRagPart,
        { type: "text", text: "Persisted text", state: "done" },
        { type: "reasoning", text: "Private note", state: "done" },
      ],
    }),
  );

  assert.deepEqual(
    parts.map((part) => part.type),
    [
      "step-start",
      "tool-list_project_documents",
      "data-statement-search-source",
      "data-rag-sources",
      "text",
      "reasoning",
    ],
  );
  assert.equal(
    parts[3]?.type === "data-rag-sources"
      ? parts[3].data.sources[0]?.snippet
      : "not-rag",
    null,
  );
});

test("decodePersistedUiParts decodes current persisted tool states", () => {
  const uiParts = validToolPartCases.flatMap((toolCase, index) => [
    {
      type: toolCase.type,
      toolCallId: `call-${index}-input`,
      state: "input-available",
      input: toolCase.input,
      title: toolCase.title,
    },
    {
      type: toolCase.type,
      toolCallId: `call-${index}-output`,
      state: "output-available",
      input: toolCase.input,
      output: toolCase.output,
      title: toolCase.title,
    },
    {
      type: toolCase.type,
      toolCallId: `call-${index}-error`,
      state: "output-error",
      input: toolCase.input,
      errorText: `${toolCase.title} failed`,
      title: toolCase.title,
    },
  ]);

  const parts = decodePersistedUiParts(chatMessage({ ui_parts: uiParts }));

  assert.deepEqual(
    parts.map((part) =>
      "state" in part ? `${part.type}:${part.state}` : part.type,
    ),
    validToolPartCases.flatMap((toolCase) => [
      `${toolCase.type}:input-available`,
      `${toolCase.type}:output-available`,
      `${toolCase.type}:output-error`,
    ]),
  );
  assert.equal(
    parts.every((part) => {
      if (!("state" in part)) return false;
      if (part.state === "input-available") {
        return !("output" in part) && !("errorText" in part);
      }
      if (part.state === "output-available") {
        return "output" in part && !("errorText" in part);
      }
      return "errorText" in part && !("output" in part);
    }),
    true,
  );
});

test("decodePersistedUiParts drops malformed persisted text, step, and tool parts", () => {
  const parts = decodePersistedUiParts(
    chatMessage({
      ui_parts: [
        { type: "step-start", extra: true },
        { type: "text", text: "has extra", state: "done", extra: true },
        { type: "text", text: "missing state" },
        { type: "reasoning", text: "missing state" },
        { type: "text", text: 42 },
        {
          type: "tool-list_project_documents",
          toolCallId: "call-streaming",
          state: "input-streaming",
          title: "Listing documents",
        },
        {
          type: "tool-list_project_documents",
          toolCallId: "call-input-with-output",
          state: "input-available",
          input: {},
          output: [],
          title: "Listing documents",
        },
        {
          type: "tool-list_project_documents",
          toolCallId: "call-missing-output",
          state: "output-available",
          input: {},
          title: "Listing documents",
        },
        {
          type: "tool-list_project_documents",
          toolCallId: "call-error-with-output",
          state: "output-error",
          input: {},
          output: [],
          errorText: "Failed",
          title: "Listing documents",
        },
        {
          type: "tool-read_file",
          toolCallId: "call-extra-tool-field",
          state: "input-available",
          input: {},
          title: "Reading PDF markdown",
          extra: true,
        },
        {
          type: "tool-read_file",
          toolCallId: "call-read-file-zero-output-offset",
          state: "output-available",
          input: { document_id: "doc-1", offset: 1, limit: 120 },
          output: { ...validReadFileOutput, offset: 0 },
          title: "Reading PDF markdown",
        },
        {
          type: "tool-unknown",
          toolCallId: "call-unknown",
          state: "output-available",
          input: {},
          output: {},
          title: "Unknown",
        },
        { type: "text", text: "Valid text", state: "done" },
      ],
    }),
  );

  assert.deepEqual(parts, [
    { type: "text", text: "Valid text", state: "done" },
  ]);
});

test("decodePersistedUiParts keeps retrieve_project_context statement context payloads", () => {
  const parts = decodePersistedUiParts(
    chatMessage({
      ui_parts: [
        {
          type: "tool-retrieve_project_context",
          toolCallId: "call-retrieve",
          state: "output-available",
          input: { query: "compactness proof", limit: 3 },
          output: [validRetrieveOutput],
          title: "Retrieving context",
        },
      ],
    }),
  );

  assert.equal(parts.length, 1);
  const [part] = parts;
  assert.equal(part?.type, "tool-retrieve_project_context");
  assert.equal(part.state, "output-available");
  const output = part.output as RetrievalResult[];
  assert.equal(
    output[0]?.statements?.[0]?.statement,
    "Every compact space has the finite subcover property.",
  );
  assert.equal(
    output[0]?.statements?.[0]?.proof_markdown_location.start_offset,
    96,
  );
});

test("decodePersistedUiParts drops retrieve_project_context outputs missing current-backend required fields", () => {
  const withoutKey = (key: string) =>
    Object.fromEntries(
      Object.entries(validRetrieveOutput).filter(
        ([entryKey]) => entryKey !== key,
      ),
    );
  const statementWithoutKey = (key: string) =>
    Object.fromEntries(
      Object.entries(validRetrieveOutput.statements[0] ?? {}).filter(
        ([entryKey]) => entryKey !== key,
      ),
    );
  const retrievePart = (output: unknown) => ({
    type: "tool-retrieve_project_context",
    toolCallId: "call-retrieve",
    state: "output-available",
    input: { query: "compactness proof", limit: 3 },
    output,
    title: "Retrieving context",
  });

  const parts = decodePersistedUiParts(
    chatMessage({
      ui_parts: [
        retrievePart([withoutKey("document_ref")]),
        retrievePart([withoutKey("source_ref")]),
        retrievePart([withoutKey("statements")]),
        retrievePart([
          {
            ...validRetrieveOutput,
            statements: [statementWithoutKey("statement_type")],
          },
        ]),
        retrievePart([
          {
            ...validRetrieveOutput,
            statements: [statementWithoutKey("author_label")],
          },
        ]),
        retrievePart([
          {
            ...validRetrieveOutput,
            statements: [statementWithoutKey("system_number")],
          },
        ]),
        { type: "text", text: "Valid text", state: "done" },
      ],
    }),
  );

  assert.deepEqual(parts, [
    { type: "text", text: "Valid text", state: "done" },
  ]);
});

test("decodePersistedUiParts drops malformed citation data parts", () => {
  const parts = decodePersistedUiParts(
    chatMessage({
      ui_parts: [
        {
          type: "data-statement-search-source",
          id: "bad-statement",
          data: {
            toolCallId: "call-bad-statement",
            document_title: "Alpha Notes",
            statement_index: 4,
            name: "Lemma 4.4",
            targets: [],
          },
        },
        {
          ...validStatementPart,
          extra: true,
        },
        {
          type: "data-rag-sources",
          id: "bad-rag",
          data: {
            toolCallId: "call-bad-rag",
            sources: [
              {
                sourceId: "doc-1:chunk:chunk_001",
                documentId: "doc-1",
                documentTitle: "Alpha Notes",
                chunkId: "chunk_001",
                citationId: "doc-1:chunk:chunk_001",
                title: "Alpha Notes",
                pageIndices: [0],
                line_regions: [],
                pdf_regions: [],
              },
            ],
          },
        },
        {
          ...validRagPart,
          data: {
            ...validRagPart.data,
            extra: true,
          },
        },
        {
          ...validRagPart,
          data: {
            ...validRagPart.data,
            sources: [
              {
                ...(validRagPart.data.sources[0] ?? {}),
                extra: true,
              },
            ],
          },
        },
        validStatementPart,
        validRagPart,
      ],
    }),
  );

  assert.deepEqual(
    parts.map((part) => part.type),
    ["data-statement-search-source", "data-rag-sources"],
  );
});

test("metadata decoder accepts canonical plural selections in order", () => {
  const selections = [
    {
      document_id: "doc-a",
      pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      text: "Selection A",
    },
    {
      document_id: "doc-b",
      pages: [{ page_index: 1, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      text: "Selection B",
    },
  ];
  assert.deepEqual(
    decodeMessageSelections(chatMessage({ selections }, "human")),
    selections,
  );
});

test("metadata decoder rejects persistence-only selection fields", () => {
  const selection = {
    document_id: "doc-a",
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selection A",
  };

  for (const privateField of [
    { raw_pdf_text: "private" },
    { source_offsets: { start: 0, end: 1 } },
    { sentence_indices: [0] },
    { statements: [] },
    { selection_expansion: {} },
  ]) {
    assert.equal(
      decodeMessageSelections(
        chatMessage(
          { selections: [{ ...selection, ...privateField }] },
          "human",
        ),
      ),
      undefined,
    );
  }
});

test("metadata decoders drop malformed selections and blank citation context", () => {
  const validSelection = {
    document_id: "doc-1",
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  };

  assert.equal(
    decodeMessageSelections(
      chatMessage(
        {
          selections: [
            {
              document_id: "doc-1",
              pages: [],
              text: "Selected text",
            },
          ],
        },
        "human",
      ),
    ),
    undefined,
  );
  assert.equal(
    decodeMessageSelections(
      chatMessage(
        {
          selections: [{ ...validSelection, text: " \n\t " }],
        },
        "human",
      ),
    ),
    undefined,
  );
  for (const rect of [
    { x0: Number.POSITIVE_INFINITY, y0: 0, x1: 1, y1: 1 },
    { x0: 1, y0: 0, x1: 1, y1: 1 },
    { x0: 2, y0: 0, x1: 1, y1: 1 },
    { x0: -Number.MAX_VALUE, y0: 0, x1: Number.MAX_VALUE, y1: 1 },
  ]) {
    assert.equal(
      decodeMessageSelections(
        chatMessage(
          {
            selections: [
              {
                ...validSelection,
                pages: [{ page_index: 0, rects: [rect] }],
              },
            ],
          },
          "human",
        ),
      ),
      undefined,
    );
  }
  assert.equal(
    decodeCitationContext(
      chatMessage({
        citation_context: { current_pdf_document_id: "   " },
      }),
    ),
    undefined,
  );
  assert.equal(
    decodeCitationContext(
      chatMessage({
        citation_context: { current_pdf_document_id: null },
      }),
    ),
    undefined,
  );
});
