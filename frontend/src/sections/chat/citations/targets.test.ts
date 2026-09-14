import test from "node:test";
import assert from "node:assert/strict";

import {
  citationTargetFromReadFileSource,
  citationTargetFromStatementCitationTarget,
  citationTargetFromStatementMention,
  citationTargetsFromMessageParts,
  highlightGeometryForCitationTarget,
} from "@/sections/chat/citations/targets";
import type {
  AssistantChatMessage,
  StatementSearchSourceData,
} from "@/lib/chat/types";

test("RAG sources derive page indexes from direct drawable regions", () => {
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
            regions: [
              { page_index: 0, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } },
              { page_index: 1, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
            ],
            snippet: "Chunk one text",
            companions: [],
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
      regions: [
        { page_index: 0, bbox_2d: [5, 6, 7, 8] },
        { page_index: 1, bbox_2d: [1, 2, 3, 4] },
      ],
      snippet: "Chunk one text",
    },
  ]);
});

test("read results expose one dedicated exact-range citation target", () => {
  const parts: AssistantChatMessage["parts"] = [
    {
      type: "data-read-file-result",
      id: "call-read",
      data: {
        document_title: "Alpha Notes",
        show_document_label: false,
        requested_start_line: 20,
        effective_limit: 10,
        start_line: 20,
        end_line: 29,
        total_lines: 40,
        preview: "00020 | Exact text",
        source: {
          citationId: "doc-1:read:20-29",
          documentId: "doc-1",
          title: "Alpha Notes",
          startLine: 20,
          endLine: 29,
          regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
        },
      },
    },
  ];

  assert.deepEqual(citationTargetsFromMessageParts(parts), [
    {
      id: "doc-1:read:20-29",
      kind: "read",
      label: "Lines 20–29",
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      startLine: 20,
      endLine: 29,
      pageIndices: [2],
      regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
      snippet: "Exact text",
    },
  ]);
});

test("read citation previews preserve complete source Markdown beyond the tool summary", () => {
  const snippet = `**Adjoints**: $F \\cong G$.\n\n${"Full passage. ".repeat(100)}\n\nFinal cited line.`;
  const target = citationTargetFromReadFileSource(
    {
      citationId: "doc-1:read:20-29",
      documentId: "doc-1",
      title: "Alpha Notes",
      startLine: 20,
      endLine: 29,
      regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
      snippet,
    },
    "Short tool summary…",
  );
  assert.equal(target.snippet, snippet);
});

test("RAG sources ignore entries without drawable regions", () => {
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
            regions: [{ page_index: 3, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
            snippet: null,
            companions: [],
          },
          {
            citationId: "unlocated",
            sourceRef: "chunk_003",
            documentId: "doc-1",
            title: "Alpha Notes",
            chunkId: "chunk_003",
            regions: [],
            snippet: null,
            companions: [],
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

test("external source targets preserve occurrences and message-owned previews", () => {
  const baseEntry = {
    source: "nlab" as const,
    source_key: "pages/synthetic-topic-alpha.md",
    title: "Synthetic Topic Alpha",
    canonical_url: "https://ncatlab.org/nlab/show/synthetic+topic+alpha",
    content: "Synthetic fixture content for topic alpha.",
    previewMarkdown: "Synthetic **fixture content** for topic alpha.",
  };
  const parts: AssistantChatMessage["parts"] = [
    {
      type: "data-external-source-tool-result",
      id: "call-external",
      data: {
        entries: [
          { ...baseEntry, sourceRef: "ext_001" },
          { ...baseEntry, sourceRef: "ext_002" },
          {
            source: "stacks",
            source_key: "synthetic-fallback.tex",
            title: "Synthetic Fallback Source",
            canonical_url: "https://stacks.math.columbia.edu/tag/ZT02",
            content: "Synthetic bounded fallback content.",
            previewMarkdown: "Synthetic bounded fallback content.",
            sourceRef: "ext_003",
          },
        ],
        source_statuses: [],
      },
    },
  ];

  const targets = citationTargetsFromMessageParts(parts, "assistant-1");

  assert.deepEqual(
    targets.map((target) => target.id),
    [
      "assistant-1:external-source:ext_001",
      "assistant-1:external-source:ext_002",
      "assistant-1:external-source:ext_003",
    ],
  );
  assert.equal(targets[0]?.kind, "external-source");
  assert.equal(targets[1]?.kind, "external-source");
  if (
    targets[0]?.kind !== "external-source" ||
    targets[1]?.kind !== "external-source"
  ) {
    return;
  }
  assert.equal(
    targets[0].entry.previewMarkdown,
    "Synthetic **fixture content** for topic alpha.",
  );
  assert.notEqual(targets[0].sourceRef, targets[1].sourceRef);
  assert.equal(targets[2]?.snippet, "Synthetic bounded fallback content.");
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
            regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
            snippet: "Theorem statement",
            companions: [
              {
                statementIndex: 45,
                name: "Theorem 4.5",
                partKind: "proof",
                regions: [
                  { page_index: 8, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } },
                ],
              },
              {
                statementIndex: 46,
                name: "Lemma 4.6",
                partKind: "statement",
                regions: [],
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

test("statement-search source produces its citeable target", () => {
  const source: StatementSearchSourceData = {
    citationId: "doc-1:statement:4",
    documentId: "doc-1",
    title: "Alpha Notes",
    statementIndex: 4,
    name: "Lemma 4.4",
    sourceRef: "doc-1:statement:4",
    regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    snippet: "**Lemma 4.4.** Every compact object is finite.",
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
      sourceRef: "doc-1:statement:4",
      pageIndices: [2],
      regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
      snippet: "**Lemma 4.4.** Every compact object is finite.",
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

test("compact statement citation-target adapter derives drawable geometry", () => {
  assert.deepEqual(
    citationTargetFromStatementCitationTarget({
      document_id: "doc-current",
      statement_index: 4,
      name: "Theorem 4.5",
      regions: [{ page_index: 7, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    }),
    {
      id: "doc-current:statement:4",
      kind: "statement",
      label: "Theorem 4.5",
      documentId: "doc-current",
      statementIndex: 4,
      name: "Theorem 4.5",
      pageIndices: [7],
      regions: [{ page_index: 7, bbox_2d: [1, 2, 3, 4] }],
      snippet: null,
    },
  );

  const secondTarget = citationTargetFromStatementCitationTarget({
    document_id: "doc-current",
    statement_index: 4,
    name: "Theorem 4.5",
    regions: [{ page_index: 3, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
  });
  assert.deepEqual(secondTarget.pageIndices, [3]);
  assert.deepEqual(secondTarget.regions, [
    { page_index: 3, bbox_2d: [1, 2, 3, 4] },
  ]);
});
