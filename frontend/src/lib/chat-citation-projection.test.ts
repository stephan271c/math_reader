import test from "node:test";
import assert from "node:assert/strict";

import { buildAssistantCitationProjection } from "@/lib/chat-citation-projection";
import type { AssistantChatMessage } from "@/lib/chat-types";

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
    ["doc-1:chunk:chunk_001"],
  );
  assert.equal(
    projection.annotations[2]?.markdown,
    "Use [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
  const textAnnotation = projection.annotations[2];
  assert.equal(
    !!textAnnotation && "inlineTargetIds" in textAnnotation,
    false,
  );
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
