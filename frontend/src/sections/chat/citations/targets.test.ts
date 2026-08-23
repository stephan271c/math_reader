import test from "node:test";
import assert from "node:assert/strict";

import {
  citationTargetFromStatementCitationTarget,
  citationTargetFromStatementMention,
  citationTargetsFromMessageParts,
  highlightGeometryForCitationTarget,
  highlightsFromSearchSource,
} from "@/sections/chat/citations/targets";
import type {
  AssistantChatMessage,
  StatementSearchSourceData,
} from "@/lib/chat/types";

test("RAG line targets retain one identity/title and preferred geometry", () => {
  const parts: AssistantChatMessage["parts"] = [
    {
      type: "data-rag-sources",
      id: "call-rag",
      data: {
        sources: [
          {
            citationId: "doc-1:chunk:chunk_001",
            sourceRef: "chunk_001",
            documentId: "doc-1",
            title: "Alpha Notes",
            chunkId: "chunk_001",
            target: {
              kind: "lines",
              regions: [
                { page_index: 0, bbox_2d: [5, 6, 7, 8] },
                { page_index: 1, bbox_2d: null, global_line_index: 10 },
              ],
            },
            snippet: "Chunk one text",
          },
        ],
      },
    },
  ];

  assert.deepEqual(citationTargetsFromMessageParts(parts), [
    {
      id: "doc-1:chunk:chunk_001",
      kind: "chunk",
      label: "chunk_001",
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_001",
      sourceRef: "chunk_001",
      pageIndices: [0, 1],
      regions: [{ page_index: 0, bbox_2d: [5, 6, 7, 8] }],
      snippet: "Chunk one text",
    },
  ]);
});

test("RAG PDF targets use explicit pages and ignore unlocated sources", () => {
  const parts: AssistantChatMessage["parts"] = [
    {
      type: "data-rag-sources",
      id: "call-rag",
      data: {
        sources: [
          {
            citationId: "located",
            sourceRef: "chunk_002",
            documentId: "doc-1",
            title: "Alpha Notes",
            chunkId: "chunk_002",
            target: { kind: "pdf", pageIndices: [3], regions: [] },
            snippet: null,
          },
          {
            citationId: "unlocated",
            sourceRef: "chunk_003",
            documentId: "doc-1",
            title: "Alpha Notes",
            chunkId: "chunk_003",
            target: null,
            snippet: null,
          },
        ],
      },
    },
  ];

  assert.deepEqual(
    citationTargetsFromMessageParts(parts).map((target) => target.id),
    ["located"],
  );
  assert.deepEqual(citationTargetsFromMessageParts(parts)[0]?.pageIndices, [3]);
});

test("one RAG target keeps its identity and separate noncontiguous companion targets", () => {
  const parts: AssistantChatMessage["parts"] = [
    {
      type: "data-rag-sources",
      id: "call-rag",
      data: {
        sources: [
          {
            citationId: "doc-1:chunk:chunk_002",
            sourceRef: "chunk_002",
            documentId: "doc-1",
            title: "Alpha Notes",
            chunkId: "chunk_002",
            target: {
              kind: "pdf",
              pageIndices: [2],
              regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
            },
            snippet: "Theorem statement",
            companions: [
              {
                statementIndex: 45,
                name: "Theorem 4.5",
                partKind: "proof",
                target: {
                  kind: "pdf",
                  pageIndices: [8],
                  regions: [{ page_index: 8, bbox_2d: [5, 6, 7, 8] }],
                },
              },
              {
                statementIndex: 46,
                name: "Lemma 4.6",
                partKind: "statement",
                target: null,
              },
            ],
          },
        ],
      },
    },
  ];

  const targets = citationTargetsFromMessageParts(parts);

  assert.deepEqual(targets, [
    {
      id: "doc-1:chunk:chunk_002",
      kind: "chunk",
      label: "chunk_002",
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_002",
      sourceRef: "chunk_002",
      companionTargets: [
        {
          statementIndex: 45,
          name: "Theorem 4.5",
          partKind: "proof",
          pageIndices: [8],
          regions: [{ page_index: 8, bbox_2d: [5, 6, 7, 8] }],
        },
      ],
      pageIndices: [2],
      regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
      snippet: "Theorem statement",
    },
  ]);
  assert.deepEqual(highlightGeometryForCitationTarget(targets[0]!), {
    pageIndices: [2, 8],
    regions: [
      { page_index: 2, bbox_2d: [1, 2, 3, 4] },
      { page_index: 8, bbox_2d: [5, 6, 7, 8] },
    ],
  });
});

test("statement-search citation and highlight share the preferred target", () => {
  const source: StatementSearchSourceData = {
    citationId: "doc-1:statement:4",
    documentId: "doc-1",
    title: "Alpha Notes",
    statementIndex: 4,
    name: "Lemma 4.4",
    target: {
      kind: "pdf" as const,
      pageIndices: [2],
      regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
    },
  };
  const parts: AssistantChatMessage["parts"] = [
    {
      type: "data-statement-search-source",
      id: "call-statement",
      data: source,
    },
  ];

  assert.deepEqual(citationTargetsFromMessageParts(parts), [
    {
      id: "doc-1:statement:4",
      kind: "statement",
      label: "Lemma 4.4",
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      statementIndex: 4,
      name: "Lemma 4.4",
      pageIndices: [2],
      regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
      snippet: null,
    },
  ]);
  assert.deepEqual(highlightsFromSearchSource(source), [
    {
      documentId: "doc-1",
      label: "Highlight Lemma 4.4",
      pageIndices: [2],
      regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
    },
  ]);
});

test("statement mentions remain minimal until citation-target hydration", () => {
  assert.deepEqual(
    citationTargetFromStatementMention({
      documentId: "doc-current",
      statementIndex: 4,
      statementName: "Theorem 4.5",
    }),
    {
      id: "doc-current:statement:4",
      kind: "statement",
      label: "Theorem 4.5",
      documentId: "doc-current",
      statementIndex: 4,
      name: "Theorem 4.5",
      pageIndices: [],
      regions: [],
      snippet: null,
    },
  );
});

test("compact statement citation-target adapter handles lines and PDF variants", () => {
  assert.deepEqual(
    citationTargetFromStatementCitationTarget({
      document_id: "doc-current",
      statement_index: 4,
      name: "Theorem 4.5",
      target: {
        kind: "lines",
        regions: [{ page_index: 7, bbox_2d: null, global_line_index: 20 }],
      },
    }),
    {
      id: "doc-current:statement:4",
      kind: "statement",
      label: "Theorem 4.5",
      documentId: "doc-current",
      statementIndex: 4,
      name: "Theorem 4.5",
      pageIndices: [7],
      regions: [],
      snippet: null,
    },
  );

  const pdfTarget = citationTargetFromStatementCitationTarget({
    document_id: "doc-current",
    statement_index: 4,
    name: "Theorem 4.5",
    target: {
      kind: "pdf",
      pageIndices: [],
      regions: [{ page_index: 3, bbox_2d: [1, 2, 3, 4] }],
    },
  });
  assert.deepEqual(pdfTarget.pageIndices, [3]);
  assert.deepEqual(pdfTarget.regions, [
    { page_index: 3, bbox_2d: [1, 2, 3, 4] },
  ]);
});

test("compact statement citation-target adapter rejects broad or malformed payloads", () => {
  assert.throws(
    () =>
      citationTargetFromStatementCitationTarget({
        document_id: " ",
        statement_index: 4,
        name: "Theorem 4.5",
        target: null,
      }),
    /Invalid statement citation target payload/,
  );
  assert.throws(
    () =>
      citationTargetFromStatementCitationTarget({
        document_id: "doc-current",
        statement_index: 4,
        name: "Theorem 4.5",
        target: null,
        statement_text: "Broad detail data is rejected.",
      }),
    /Invalid statement citation target payload/,
  );
});
