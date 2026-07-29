import test from "node:test";
import assert from "node:assert/strict";

import { buildAssistantCitationProjection } from "@/sections/chat/citations/projection";
import {
  messageWithRagSources,
  multiChunkTargets,
} from "@/sections/chat/citations/test-fixtures";
import type { StatementCitationTarget } from "@/sections/chat/citations/targets";
import type { AssistantChatMessage } from "@/lib/chat/types";

test("assistant citation projection exposes render-ready citation and highlight models", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      {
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
              markdownStartLine: null,
              markdownEndLine: null,
              line_regions: [],
              pdf_regions: [],
              snippet: "Chunk one text",
            },
          ],
        },
      },
      {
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
      },
      { type: "text", text: "Use [source:chunk_001].", state: "done" },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.equal("citationIndex" in projection, false);
  assert.equal("messageStatementDocumentId" in projection, false);
  assert.equal("statementSearchSourcesByToolCallId" in projection, false);
  assert.deepEqual(
    projection.citationTargets.map((target) => target.id),
    ["doc-1:chunk:chunk_001", "doc-1:statement:4"],
  );
  assert.equal(
    projection.annotations[2]?.markdown,
    "Use [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
  const textAnnotation = projection.annotations[2];
  assert.equal(!!textAnnotation && "inlineTargetIds" in textAnnotation, false);
  assert.equal(
    !!textAnnotation && "explicitChunkTargetIds" in textAnnotation,
    false,
  );
  assert.equal(projection.sourceRow, null);
  assert.deepEqual(
    projection.statementSearchHighlightTargetsByToolCallId[
      "call-statement"
    ]?.map((target) => ({
      documentId: target.documentId,
      label: target.label,
      pageIndices: target.pageIndices,
    })),
    [
      {
        documentId: "doc-1",
        label: "Highlight statement",
        pageIndices: [2],
      },
    ],
  );
});

test("assistant citation projection consumes typed source parts without decoding again", () => {
  const message: AssistantChatMessage = {
    id: "assistant-typed-source",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-statement-search-source",
        data: {
          toolCallId: " call-with-significant-spacing ",
          document_id: "doc-1",
          document_title: "Notes",
          statement_index: 1,
          name: "Lemma 1",
          targets: [],
        },
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.deepEqual(projection.statementSearchHighlightTargetsByToolCallId, {
    " call-with-significant-spacing ": [],
  });
});

test("assistant citation projection renders a read-file source marker inside a block quote", () => {
  const message = messageWithRagSources(
    [
      '### What is an "anima"?',
      "",
      "> An anima is just a **homotopy type**, but viewed as an object",
      "> in its natural ambient $\\infty$-category rather than its 1-categorical shadow.",
      "> [source:chunk_002]",
    ].join("\n"),
    multiChunkTargets,
  );

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[1]?.markdown,
    [
      '### What is an "anima"?',
      "",
      "> An anima is just a **homotopy type**, but viewed as an object",
      "> in its natural ambient $\\infty$-category rather than its 1-categorical shadow.",
      "> [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002)",
    ].join("\n"),
  );
});

test("assistant citation projection prefers loaded statement targets over message duplicates", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      {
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
      },
    ],
  };
  const loadedStatementTarget: StatementCitationTarget = {
    id: "doc-1:statement:4",
    kind: "statement",
    label: "Lemma 4.4",
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    statementIndex: 4,
    name: "Lemma 4.4",
    statementType: "Lemma",
    authorLabel: "4.4",
    systemNumber: "L4.4",
    aliases: ["Lemma 4.4", "L4.4"],
    pageIndices: [7],
    markdownStartLine: 20,
    markdownEndLine: 22,
    regions: [],
    snippet: null,
  };

  const projection = buildAssistantCitationProjection(message, {
    "doc-1": [loadedStatementTarget],
  });
  const matchingTargets = projection.citationTargets.filter(
    (target) => target.id === "doc-1:statement:4",
  );

  assert.deepEqual(matchingTargets, [loadedStatementTarget]);
});

test("assistant citation projection ignores raw retrieve_project_context output without decoded data parts", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "tool-retrieve_project_context",
        toolCallId: "call-rag",
        state: "output-available",
        input: { query: "lemma", scope: null, document_id: null },
        output: [
          {
            document_id: "doc-1",
            document_title: "Alpha Notes",
            chunk_id: "chunk_001",
            citation_id: "doc-1:chunk:chunk_001",
            score: 0.1,
            text: "Chunk one text",
            markdown_location: {
              start_line: 10,
              end_line: 12,
              start_offset: 100,
              end_offset: 200,
            },
            statements: [],
          },
        ],
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.deepEqual(projection.citationTargets, []);
  assert.equal(projection.sourceRow, null);
});

test("explicit source token for chunk 1 leaves chunks 2 and 3 in other sources row", () => {
  const targets = multiChunkTargets;
  const projection = buildAssistantCitationProjection(
    messageWithRagSources(
      "This follows from [source:doc-1:chunk:chunk_001].",
      targets,
    ),
  );

  assert.equal(
    projection.annotations[1]?.markdown,
    "This follows from [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
  assert.equal(projection.sourceRow?.label, "Other sources");
  assert.deepEqual(
    projection.sourceRow?.buttons.map((button) => ({
      id: button.target.id,
      label: button.label,
    })),
    [
      { id: "doc-1:chunk:chunk_002", label: "2" },
      { id: "doc-1:chunk:chunk_003", label: "3" },
    ],
  );
});

test("grouped source token renders separate chunk citation links and fallback row", () => {
  const targets = multiChunkTargets;
  const projection = buildAssistantCitationProjection(
    messageWithRagSources(
      "This follows from [source:chunk_001, chunk_002].",
      targets,
    ),
  );

  assert.equal(
    projection.annotations[1]?.markdown,
    "This follows from [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002).",
  );
  assert.equal(projection.sourceRow?.label, "Other sources");
  assert.deepEqual(
    projection.sourceRow?.buttons.map((button) => ({
      id: button.target.id,
      label: button.label,
    })),
    [{ id: "doc-1:chunk:chunk_003", label: "3" }],
  );
});

test("assistant citation projection uses one index for markdown and source rows", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {},
    parts: [
      {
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
              markdownStartLine: 10,
              markdownEndLine: 12,
              line_regions: [],
              pdf_regions: [],
              snippet: "Chunk one text",
            },
            {
              sourceId: "doc-1:chunk:chunk_002",
              sourceRef: "chunk_002",
              documentId: "doc-1",
              documentRef: "D1",
              documentTitle: "Alpha Notes",
              chunkId: "chunk_002",
              citationId: "doc-1:chunk:chunk_002",
              title: "Alpha Notes",
              pageIndices: [1],
              markdownStartLine: 20,
              markdownEndLine: 22,
              line_regions: [],
              pdf_regions: [],
              snippet: "Chunk two text",
            },
          ],
        },
      },
      {
        type: "text",
        text: "Use [source:chunk_001].",
        state: "done",
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[1]?.markdown,
    "Use [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
  assert.equal(projection.sourceRow?.label, "Other sources");
  assert.deepEqual(
    projection.sourceRow?.buttons.map((button) => ({
      id: button.target.id,
      label: button.label,
      title: button.title,
    })),
    [
      {
        id: "doc-1:chunk:chunk_002",
        label: "2",
        title: "Chunk two text",
      },
    ],
  );
});

test("explicit source tokens for all chunks render no fallback row", () => {
  const targets = multiChunkTargets;
  const projection = buildAssistantCitationProjection(
    messageWithRagSources(
      "[source:doc-1:chunk:chunk_001] [source:doc-1:chunk:chunk_002] [source:doc-1:chunk:chunk_003]",
      targets,
    ),
  );

  assert.equal(projection.sourceRow, null);
});
