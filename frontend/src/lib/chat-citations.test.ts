import test from "node:test";
import assert from "node:assert/strict";

import {
  annotateMarkdownWithCitations,
  buildAssistantCitationProjection,
  citationHighlightTargetsFromStatementSearchSource,
  citationTargetFromStatementDetail,
  citationUrlTransform,
  citationTargetsFromStatementCatalog,
  citationTargetsFromMessageParts,
  sourceRowTargetLabel,
  sourceRowTargetLabels,
  type CitationTarget,
} from "@/lib/chat-citations";
import {
  citationDocumentIdsFromMessages,
  citationDocumentIdsKey,
  nextCitationDocumentIdsToLoad,
} from "@/lib/chat-citation-documents";
import { CitationIndex } from "@/lib/chat-citation-index";
import { fallbackSourceRow } from "@/lib/chat-citation-labels";
import type { AssistantChatMessage, RagSourceData } from "@/lib/chat-types";
import { findStatementReferenceMatches } from "@/lib/statement-reference-matcher";

function chunkCitationTarget(options: {
  documentId: string;
  chunkId: string;
  documentTitle?: string;
  documentRef?: string;
  sourceRef?: string;
  pageIndices?: number[];
  snippet?: string | null;
  markdownStartLine?: number | null;
  markdownEndLine?: number | null;
}): CitationTarget {
  return {
    id: `${options.documentId}:chunk:${options.chunkId}`,
    kind: "chunk",
    label: options.chunkId,
    documentId: options.documentId,
    ...(options.documentRef ? { documentRef: options.documentRef } : {}),
    documentTitle: options.documentTitle,
    chunkId: options.chunkId,
    ...(options.sourceRef ? { sourceRef: options.sourceRef } : {}),
    pageIndices: options.pageIndices ?? [],
    markdownStartLine: options.markdownStartLine ?? null,
    markdownEndLine: options.markdownEndLine ?? null,
    regions: [],
    snippet: options.snippet ?? null,
  };
}

function statementCitationTarget(options: {
  documentId: string;
  statementIndex: number;
  name: string;
  documentTitle?: string;
  statementType?: string | null;
  authorLabel?: string | null;
  systemNumber?: string | null;
  aliases?: string[];
  pageIndices?: number[];
  snippet?: string | null;
}): CitationTarget {
  return {
    id: `${options.documentId}:statement:${options.statementIndex}`,
    kind: "statement",
    label: options.name,
    documentId: options.documentId,
    documentTitle: options.documentTitle,
    statementIndex: options.statementIndex,
    name: options.name,
    statementType: options.statementType ?? null,
    authorLabel: options.authorLabel ?? null,
    systemNumber: options.systemNumber ?? null,
    aliases: options.aliases ?? [],
    pageIndices: options.pageIndices ?? [],
    markdownStartLine: null,
    markdownEndLine: null,
    regions: [],
    snippet: options.snippet ?? null,
  };
}

const retrievalTargets: CitationTarget[] = [
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_001",
    pageIndices: [0],
    snippet: "Chunk one text",
    markdownStartLine: 10,
    markdownEndLine: 12,
  }),
  statementCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    statementIndex: 4,
    name: "Theorem 4.5",
    statementType: "Theorem",
    authorLabel: "4.5",
    systemNumber: "T4.5",
    pageIndices: [0],
    snippet: "Theorem statement.",
  }),
];

const multiChunkTargets: CitationTarget[] = [
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_001",
    pageIndices: [0],
    snippet: "Chunk one text",
  }),
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_002",
    pageIndices: [1],
    snippet: "Chunk two text",
  }),
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_003",
    pageIndices: [2],
    snippet: "Chunk three text",
  }),
];

const ragSourcesPart = {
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
        line_regions: [{ page_index: 0, bbox_2d: [5, 6, 7, 8] }],
        pdf_regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
        snippet: "Chunk one text",
      },
    ],
  },
};

function ragSourceDataFromTarget(
  target: CitationTarget,
  index: number,
): RagSourceData | null {
  if (target.kind !== "chunk" || !target.chunkId) return null;
  return {
    sourceId: target.id,
    sourceRef: target.sourceRef ?? target.chunkId,
    documentId: target.documentId,
    documentRef: target.documentRef ?? `D${index + 1}`,
    documentTitle: target.documentTitle ?? "",
    chunkId: target.chunkId,
    citationId: target.id,
    title: target.documentTitle ?? "",
    pageIndices: target.pageIndices,
    markdownStartLine: target.markdownStartLine ?? null,
    markdownEndLine: target.markdownEndLine ?? null,
    line_regions: [],
    pdf_regions: [],
    snippet: target.snippet ?? null,
  };
}

function messageWithRagSources(
  markdown: string,
  targets: CitationTarget[],
): AssistantChatMessage {
  return {
    id: "assistant-1",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-rag-sources",
        id: "call-rag",
        data: {
          toolCallId: "call-rag",
          sources: targets.flatMap((target, index) => {
            const sourceData = ragSourceDataFromTarget(target, index);
            return sourceData ? [sourceData] : [];
          }),
        },
      },
      { type: "text", text: markdown, state: "done" },
    ],
  };
}

const compactRetrievalOutput = [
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
    statements: [
      {
        name: "Theorem 4.5",
        statement_type: "Theorem",
        author_label: "4.5",
        system_number: "T4.5",
        reference_names: ["Lemma 4.1"],
        used_by_names: [],
        markdown_location: { start_line: 11, end_line: 12 },
      },
    ],
  },
];

test("citation URL transform preserves citation hrefs and sanitizes unsafe urls", () => {
  assert.equal(
    citationUrlTransform("citation:doc-1%3Astatement%3A4", "href"),
    "citation:doc-1%3Astatement%3A4",
  );
  assert.equal(citationUrlTransform("javascript:alert(1)", "href"), "");
  assert.equal(
    citationUrlTransform("https://example.test/paper", "href"),
    "https://example.test/paper",
  );
  assert.equal(
    citationUrlTransform("citation:doc-1%3Astatement%3A4", "src"),
    "",
  );
});

test("citationTargetsFromMessageParts reads RAG source artifact data", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "tool-retrieve_project_context",
      state: "output-available",
      output: compactRetrievalOutput,
    },
    ragSourcesPart,
  ]);

  assert.deepEqual(
    targets.map((target) => target.id),
    ["doc-1:chunk:chunk_001"],
  );
  assert.deepEqual(targets[0], {
    id: "doc-1:chunk:chunk_001",
    kind: "chunk",
    label: "chunk_001",
    documentId: "doc-1",
    documentRef: "D1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_001",
    sourceRef: "chunk_001",
    pageIndices: [0],
    markdownStartLine: 10,
    markdownEndLine: 12,
    regions: [{ page_index: 0, bbox_2d: [5, 6, 7, 8] }],
    snippet: "Chunk one text",
  });
});

test("citationTargetsFromMessageParts ignores compact RAG tool output geometry", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "tool-retrieve_project_context",
      state: "output-available",
      output: compactRetrievalOutput,
    },
  ]);

  assert.deepEqual(targets, []);
});

test("citationTargetsFromMessageParts ignores retrieve_project_context output without data part", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "tool-retrieve_project_context",
      state: "output-available",
      output: compactRetrievalOutput,
    },
  ]);

  assert.deepEqual(targets, []);
});

test("citation document id key is stable across repeated message objects", () => {
  const firstMessages = [
    {
      role: "assistant",
      metadata: {
        citation_context: { current_pdf_document_id: "doc-2" },
      },
    },
    {
      role: "assistant",
      metadata: {
        citation_context: { current_pdf_document_id: "doc-1" },
      },
    },
  ];
  const nextMessages = firstMessages.map((message) => ({ ...message }));

  assert.equal(
    citationDocumentIdsKey(citationDocumentIdsFromMessages(firstMessages)),
    citationDocumentIdsKey(citationDocumentIdsFromMessages(nextMessages)),
  );
  assert.deepEqual(citationDocumentIdsFromMessages(firstMessages), [
    "doc-1",
    "doc-2",
  ]);
});

test("citation document loading skips loaded and in-flight document ids", () => {
  assert.deepEqual(
    nextCitationDocumentIdsToLoad(
      ["doc-1", "doc-2", "doc-3"],
      new Set(["doc-1"]),
      new Set(["doc-2"]),
    ),
    ["doc-3"],
  );
});

test("failed citation document loads can be marked loaded to prevent retries", () => {
  const loadedAfterFailure = new Set(["doc-failed"]);

  assert.deepEqual(
    nextCitationDocumentIdsToLoad(
      ["doc-failed", "doc-new"],
      loadedAfterFailure,
      new Set(),
    ),
    ["doc-new"],
  );
});

test("statement names get first inline marker case-insensitively", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "theorem 4.5 implies the result. Theorem 4.5 is reused.",
    targets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "theorem 4.5 [2](citation:doc-1%3Astatement%3A4) implies the result. Theorem 4.5 is reused.",
  );
});

test("statement names match with flexible whitespace", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "Use THEOREM    4.5 now.",
    targets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "Use THEOREM    4.5 [2](citation:doc-1%3Astatement%3A4) now.",
  );
});

test("statement names fall back to exact name matching without statement type", () => {
  const targets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      statement_index: 4,
      name: "Statement 4",
      statement_type: null,
    },
  ]);

  const annotation = annotateMarkdownWithCitations(
    "Use statement    4 now.",
    targets,
    { currentStatementDocumentId: "doc-current" },
  );

  assert.equal(
    annotation.markdown,
    "Use statement    4 [1](citation:doc-current%3Astatement%3A4) now.",
  );
});

test("statement targets without names do not use statement index fallbacks", () => {
  const targets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      statement_index: 4,
      name: null,
      statement_type: "Theorem",
      author_label: null,
      system_number: null,
    },
  ]);

  const annotation = annotateMarkdownWithCitations("Use Theorem 4.", targets, {
    currentStatementDocumentId: "doc-current",
  });

  assert.equal(targets[0]?.label, "Statement");
  assert.equal(annotation.markdown, "Use Theorem 4.");
});

test("statement names tolerate minor statement type spelling errors", () => {
  const targets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
    },
    {
      document_id: "doc-current",
      statement_index: 2,
      name: "Lemma 2",
      statement_type: "Lemma",
      author_label: "2",
    },
  ]);

  const theoremAnnotation = annotateMarkdownWithCitations(
    "Use Theorm 4.5 and Teorem 4.5.",
    targets,
    { currentStatementDocumentId: "doc-current" },
  );
  const lemmaAnnotation = annotateMarkdownWithCitations(
    "Use Lema 2.",
    targets,
    {
      currentStatementDocumentId: "doc-current",
    },
  );

  assert.equal(
    theoremAnnotation.markdown,
    "Use Theorm 4.5 [1](citation:doc-current%3Astatement%3A4) and Teorem 4.5.",
  );
  assert.equal(
    lemmaAnnotation.markdown,
    "Use Lema 2 [2](citation:doc-current%3Astatement%3A2).",
  );
});

test("statement names match system numbers and aliases after statement type", () => {
  const targetsWithSystemNumber = retrievalTargets;
  const systemNumberAnnotation = annotateMarkdownWithCitations(
    "Use Theorem T4.5.",
    targetsWithSystemNumber,
    { currentStatementDocumentId: "doc-1" },
  );

  const targetsWithAlias = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
      aliases: ["T4.5"],
    },
  ]);
  const aliasAnnotation = annotateMarkdownWithCitations(
    "Use Theorem T4.5.",
    targetsWithAlias,
    { currentStatementDocumentId: "doc-current" },
  );

  assert.equal(
    systemNumberAnnotation.markdown,
    "Use Theorem T4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
  assert.equal(
    aliasAnnotation.markdown,
    "Use Theorem T4.5 [1](citation:doc-current%3Astatement%3A4).",
  );
});

test("statement matching requires the exact normalized label", () => {
  const targets = retrievalTargets;
  const wrongLabel = annotateMarkdownWithCitations(
    "Use Theorem 4.6.",
    targets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );
  const bareLabel = annotateMarkdownWithCitations("Use 4.5.", targets, {
    currentStatementDocumentId: "doc-1",
  });
  const bareSystemLabel = annotateMarkdownWithCitations("Use T4.5.", targets, {
    currentStatementDocumentId: "doc-1",
  });
  const internalStatementIndex = annotateMarkdownWithCitations(
    "Use Theorem 4.",
    targets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );

  assert.equal(wrongLabel.markdown, "Use Theorem 4.6.");
  assert.equal(bareLabel.markdown, "Use 4.5.");
  assert.equal(bareSystemLabel.markdown, "Use T4.5.");
  assert.equal(internalStatementIndex.markdown, "Use Theorem 4.");
});

test("findStatementReferenceMatches is reusable outside markdown annotation", () => {
  const matches = findStatementReferenceMatches("Apply Teorem 4.5.", [
    {
      id: "doc-1:statement:4",
      name: "Theorem 4.5",
      statementType: "Theorem",
      authorLabel: "4.5",
      statementIndex: 4,
    },
  ]);

  assert.deepEqual(
    matches.map((match) => ({
      id: match.target.id,
      start: match.start,
      end: match.end,
    })),
    [{ id: "doc-1:statement:4", start: 6, end: 16 }],
  );
});

test("longer statement names win over overlapping shorter names", () => {
  const targets = [
    {
      id: "doc-1:statement:1",
      kind: "statement" as const,
      label: "Theorem 4",
      documentId: "doc-1",
      statementIndex: 1,
      name: "Theorem 4",
      statementType: "Theorem",
      authorLabel: "4",
      pageIndices: [0],
      regions: [],
    },
    {
      id: "doc-1:statement:2",
      kind: "statement" as const,
      label: "Theorem 4.5",
      documentId: "doc-1",
      statementIndex: 2,
      name: "Theorem 4.5",
      statementType: "Theorem",
      authorLabel: "4.5",
      pageIndices: [0],
      regions: [],
    },
  ];

  const annotation = annotateMarkdownWithCitations(
    "Use Theorem 4.5.",
    targets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );

  assert.equal(
    annotation.markdown,
    "Use Theorem 4.5 [2](citation:doc-1%3Astatement%3A2).",
  );
});

test("statement matching skips code and math segments", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "`Theorem 4.5` and $Theorem 4.5$ then Theorem 4.5.",
    targets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "`Theorem 4.5` and $Theorem 4.5$ then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
});

test("statement matching skips existing inline links", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "[Theorem 4.5](https://example.test) then Theorem 4.5.",
    targets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "[Theorem 4.5](https://example.test) then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
});

test("statement matching skips image alt text", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "![Theorem 4.5](figure.png) then Theorem 4.5.",
    targets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "![Theorem 4.5](figure.png) then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
});

test("statement matching skips reference-style links", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "[Theorem 4.5][thm-45] then Theorem 4.5.",
    targets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "[Theorem 4.5][thm-45] then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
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

test("grouped source token renders separate chunk citation links", () => {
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

test("grouped citation token renders separate chunk citation links", () => {
  const targets = multiChunkTargets;
  const annotation = annotateMarkdownWithCitations(
    "This follows from [citation:chunk_001, chunk_002].",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "This follows from [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002).",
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

test("statement search highlight targets share decoded region/page helpers", () => {
  const targets = citationHighlightTargetsFromStatementSearchSource({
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
      {
        kind: "proof",
        label: "Highlight proof",
        page_indices: [],
        line_regions: [
          {
            page_index: 3,
            bbox_2d: null,
            global_line_index: 10,
          },
        ],
        pdf_regions: [],
      },
    ],
  });

  assert.deepEqual(targets, [
    {
      documentId: "doc-1",
      label: "Highlight statement",
      regions: [],
      pageIndices: [2],
    },
    {
      documentId: "doc-1",
      label: "Highlight proof",
      regions: [],
      pageIndices: [3],
    },
  ]);
});

test("grouped aliased source refs resolve separate chunks", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_001",
      sourceRef: "D1:chunk_001",
      pageIndices: [0],
      snippet: "First chunk",
    }),
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_002",
      sourceRef: "D1:chunk_002",
      pageIndices: [1],
      snippet: "Second chunk",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:D1:chunk_001, D1:chunk_002].",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "Use [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002).",
  );
});

test("partially unresolved grouped source token stays literal", () => {
  const targets = multiChunkTargets;
  const annotation = annotateMarkdownWithCitations(
    "Use [source:chunk_001, chunk_999].",
    targets,
  );
  const row = fallbackSourceRow(targets, { explicitChunkTargetIds: [] });

  assert.equal(annotation.markdown, "Use [source:chunk_001, chunk_999].");
  assert.equal(row?.label, "Sources");
  assert.deepEqual(
    row?.targets.map((target) => target.id),
    ["doc-1:chunk:chunk_001", "doc-1:chunk:chunk_002", "doc-1:chunk:chunk_003"],
  );
});

test("ambiguous grouped source token stays literal", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_001",
      pageIndices: [1],
      snippet: "Second document",
    }),
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_002",
      pageIndices: [0],
      snippet: "Second chunk",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:chunk_001, chunk_002].",
    targets,
  );

  assert.equal(annotation.markdown, "Use [source:chunk_001, chunk_002].");
});

test("explicit source token for statement renders document title and statement name", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "Source: [source:doc-1:statement:4]",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "Source: [Alpha Notes: Theorem 4.5](citation:doc-1%3Astatement%3A4)",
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

test("fallback source row appears when chunks exist without source tokens", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations("Plain answer.", targets);
  const row = fallbackSourceRow(targets, { explicitChunkTargetIds: [] });

  assert.equal(annotation.markdown, "Plain answer.");
  assert.equal(row?.label, "Sources");
  assert.deepEqual(
    row?.targets.map((target) => target.id),
    ["doc-1:chunk:chunk_001"],
  );
});

test("source row labels use numeric chunk suffixes without leading zeroes", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First chunk",
    }),
    chunkCitationTarget({
      documentId: "doc-1",
      chunkId: "chunk_009",
      pageIndices: [1],
      snippet: "Ninth chunk",
    }),
  ];

  assert.equal(sourceRowTargetLabel(targets[0], 10), "1");
  assert.equal(sourceRowTargetLabel(targets[1], 10), "9");
});

test("source row labels fall back to target label and index", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      chunkId: "appendix",
      pageIndices: [0],
      snippet: "Appendix chunk",
    }),
  ];
  const targetWithoutLabel: CitationTarget = {
    ...targets[0],
    chunkId: undefined,
    label: "",
  };

  assert.equal(sourceRowTargetLabel(targets[0], 7), "appendix");
  assert.equal(sourceRowTargetLabel(targetWithoutLabel, 7), "7");
});

test("source row labels add document discriminators for duplicate chunk suffixes across documents", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_001",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];

  assert.deepEqual(
    sourceRowTargetLabels(targets, (_target, index) => index + 1),
    ["Alpha Notes:1", "Beta Notes:1"],
  );
});

test("source row labels add stable ordinals when document titles are duplicated", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Paper",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Paper",
      chunkId: "chunk_001",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];

  assert.deepEqual(
    sourceRowTargetLabels(targets, (_target, index) => index + 1),
    ["Paper (D1):1", "Paper (D2):1"],
  );
});

test("source row labels leave unique and non-canonical labels unchanged", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First chunk",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      chunkId: "chunk_002",
      pageIndices: [1],
      snippet: "Second chunk",
    }),
    chunkCitationTarget({
      documentId: "doc-3",
      chunkId: "section_001",
      pageIndices: [2],
      snippet: "Appendix chunk",
    }),
    chunkCitationTarget({
      documentId: "doc-4",
      chunkId: "first-chunk",
      pageIndices: [3],
      snippet: "Named chunk",
    }),
  ];

  assert.deepEqual(
    sourceRowTargetLabels(targets, (_target, index) => index + 1),
    ["1", "2", "section_001", "first-chunk"],
  );
});

test("statement name citations do not suppress chunk source row", () => {
  const targets = retrievalTargets;
  const annotation = annotateMarkdownWithCitations(
    "Use Theorem 4.5.",
    targets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );
  const row = fallbackSourceRow(targets, { explicitChunkTargetIds: [] });

  assert.equal(
    annotation.markdown,
    "Use Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
  assert.equal(row?.label, "Sources");
  assert.deepEqual(
    row?.targets.map((target) => target.id),
    ["doc-1:chunk:chunk_001"],
  );
});

test("ambiguous bare chunk source token is not replaced and keeps fallback rows", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_001",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Ambiguous [source:chunk_001].",
    targets,
  );
  const row = fallbackSourceRow(targets, { explicitChunkTargetIds: [] });

  assert.equal(annotation.markdown, "Ambiguous [source:chunk_001].");
  assert.equal(row?.label, "Sources");
  assert.deepEqual(
    row?.targets.map((target) => target.id),
    ["doc-1:chunk:chunk_001", "doc-2:chunk:chunk_001"],
  );
});

test("document-qualified source token resolves the intended target", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_001",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:doc-2:chunk:chunk_001].",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "Use [Beta Notes (chunk 1)](citation:doc-2%3Achunk%3Achunk_001).",
  );
});

test("aliased source ref token resolves the intended target when chunk ids repeat", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_026",
      sourceRef: "D1:chunk_026",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_026",
      sourceRef: "D2:chunk_026",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:D2:chunk_026].",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "Use [Beta Notes (chunk 26)](citation:doc-2%3Achunk%3Achunk_026).",
  );
});

test("duplicate source ref token stays literal when ambiguous", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_026",
      sourceRef: "D1:chunk_026",
      pageIndices: [0],
      snippet: "First result set",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_026",
      sourceRef: "D1:chunk_026",
      pageIndices: [1],
      snippet: "Second result set",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:D1:chunk_026].",
    targets,
  );

  assert.equal(annotation.markdown, "Use [source:D1:chunk_026].");
});

test("CitationIndex resolves exact ids and only unique source refs or chunk ids", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_026",
      sourceRef: "D1:chunk_026",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_026",
      sourceRef: "D2:chunk_026",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];
  const index = new CitationIndex(targets);

  assert.equal(
    index.resolveSourceRef("doc-2:chunk:chunk_026")?.documentId,
    "doc-2",
  );
  assert.equal(index.resolveSourceRef("D2:chunk_026")?.documentId, "doc-2");
  assert.equal(index.resolveSourceRef("chunk_026"), null);
  assert.deepEqual(
    Array.from(index.documentLabels.values()).map((label) => label.label),
    ["Alpha Notes", "Beta Notes"],
  );
});

test("document-qualified typo source token stays literal when chunk id is ambiguous", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_026",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_026",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:doc-typo:chunk:chunk_026].",
    targets,
  );

  assert.equal(annotation.markdown, "Use [source:doc-typo:chunk:chunk_026].");
});

test("document-qualified source token includes ordinal when document titles are duplicated", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Paper",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Paper",
      chunkId: "chunk_001",
      pageIndices: [1],
      snippet: "Second document",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:doc-2:chunk:chunk_001].",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "Use [Paper (D2, chunk 1)](citation:doc-2%3Achunk%3Achunk_001).",
  );
});

test("statement source token includes ordinal when document titles are duplicated", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Paper",
      chunkId: "chunk_001",
      pageIndices: [0],
      snippet: "First document",
    }),
    statementCitationTarget({
      documentId: "doc-1",
      documentTitle: "Paper",
      statementIndex: 4,
      name: "Theorem 4.5",
      pageIndices: [0],
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Paper",
      chunkId: "chunk_001",
      pageIndices: [1],
      snippet: "Second document",
    }),
    statementCitationTarget({
      documentId: "doc-2",
      documentTitle: "Paper",
      statementIndex: 4,
      name: "Theorem 4.5",
      pageIndices: [1],
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Source: [source:doc-2:statement:4]",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "Source: [Paper (D2): Theorem 4.5](citation:doc-2%3Astatement%3A4)",
  );
});

test("unique bare chunk source token still resolves", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_unique",
      pageIndices: [0],
      snippet: "Only chunk",
    }),
  ];
  const annotation = annotateMarkdownWithCitations(
    "Use [source:chunk_unique].",
    targets,
  );

  assert.equal(
    annotation.markdown,
    "Use [Alpha Notes (chunk_unique)](citation:doc-1%3Achunk%3Achunk_unique).",
  );
});

test("current-document statement target gets a marker without RAG output", () => {
  const targets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
    },
  ]);

  const annotation = annotateMarkdownWithCitations(
    "Use Theorem 4.5.",
    targets,
    {
      currentStatementDocumentId: "doc-current",
    },
  );

  assert.equal(
    annotation.markdown,
    "Use Theorem 4.5 [1](citation:doc-current%3Astatement%3A4).",
  );
  assert.deepEqual(targets[0]?.pageIndices, []);
  assert.deepEqual(targets[0]?.regions, []);
});

test("statement detail does not hydrate statement target geometry from proof", () => {
  const target = citationTargetFromStatementDetail({
    document_id: "doc-current",
    document_title: "Current Notes",
    statement_index: 4,
    name: "Theorem 4.5",
    statement_type: "Theorem",
    author_label: "4.5",
    system_number: "T4.5",
    aliases: ["Theorem 4.5", "4.5", "T4.5"],
    statement_text: "Theorem 4.5. A useful result.",
    proof_text: "Proof.",
    references: [],
    used_by: [],
    page_indices: [],
    pdf_regions: [],
    line_regions: [],
    markdown_start_line: null,
    markdown_end_line: null,
    proof_page_indices: [2],
    proof_pdf_regions: [{ page_index: 2, bbox_2d: [5, 6, 7, 8] }],
    proof_line_regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
    proof_markdown_start_line: 12,
    proof_markdown_end_line: 14,
  });

  assert.equal(target.id, "doc-current:statement:4");
  assert.equal(target.documentTitle, "Current Notes");
  assert.deepEqual(target.pageIndices, []);
  assert.deepEqual(target.regions, []);
  assert.equal(target.markdownStartLine, null);
  assert.equal(target.markdownEndLine, null);
});

test("statement from non-current document does not get an automatic marker", () => {
  const targets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-other",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
    },
  ]);

  const annotation = annotateMarkdownWithCitations(
    "Use Theorem 4.5.",
    targets,
    {
      currentStatementDocumentId: "doc-current",
    },
  );

  assert.equal(annotation.markdown, "Use Theorem 4.5.");
});

test("statement target does not get an automatic marker without message document context", () => {
  const targets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
    },
  ]);

  const annotation = annotateMarkdownWithCitations("Use Theorem 4.5.", targets);

  assert.equal(annotation.markdown, "Use Theorem 4.5.");
});

test("duplicate statement names in current document choose lowest statement index", () => {
  const targets: CitationTarget[] = [
    {
      id: "doc-current:statement:5",
      kind: "statement",
      label: "Theorem 4.5",
      documentId: "doc-current",
      statementIndex: 5,
      name: "Theorem 4.5",
      statementType: "Theorem",
      authorLabel: "4.5",
      pageIndices: [0],
      regions: [],
    },
    {
      id: "doc-current:statement:2",
      kind: "statement",
      label: "Theorem 4.5",
      documentId: "doc-current",
      statementIndex: 2,
      name: "Theorem 4.5",
      statementType: "Theorem",
      authorLabel: "4.5",
      pageIndices: [0],
      regions: [],
    },
  ];

  const annotation = annotateMarkdownWithCitations(
    "Use Theorem 4.5.",
    targets,
    {
      currentStatementDocumentId: "doc-current",
    },
  );

  assert.equal(
    annotation.markdown,
    "Use Theorem 4.5 [2](citation:doc-current%3Astatement%3A2).",
  );
});
