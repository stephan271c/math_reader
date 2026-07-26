import test from "node:test";
import assert from "node:assert/strict";

import {
  citationHighlightTargetsFromStatementSearchSource,
  citationTargetFromStatementDetail,
  citationTargetsFromMessageParts,
  citationTargetsFromStatementCatalog,
} from "@/sections/chat/citations/targets";
import type { DocumentStatementDetailRead } from "@/lib/api/backend";
import type { AssistantChatMessage } from "@/lib/chat/types";

const compactRetrievalOutput = [
  {
    document_id: "doc-1",
    document_title: "Alpha Notes",
    document_ref: "D1",
    chunk_id: "chunk_001",
    source_ref: "chunk_001",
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
        statement: "A useful result.",
        proof: null,
        reference_names: ["Lemma 4.1"],
        used_by_names: [],
        markdown_location: {
          start_line: 11,
          end_line: 12,
          start_offset: null,
          end_offset: null,
        },
        proof_markdown_location: {
          start_line: null,
          end_line: null,
          start_offset: null,
          end_offset: null,
        },
      },
    ],
  },
];

const ragSourcesPart: AssistantChatMessage["parts"][number] = {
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

function statementDetailFixture(
  overrides: Partial<DocumentStatementDetailRead> = {},
): DocumentStatementDetailRead {
  return {
    document_id: "doc-current",
    document_title: "Current Notes",
    statement_index: 4,
    name: "Theorem 4.5",
    statement_type: "Theorem",
    system_number: "5",
    statement_text: "Theorem 4.5. A useful result.",
    references: [],
    used_by: [],
    ...overrides,
  };
}

test("citationTargetsFromMessageParts reads RAG source artifact data", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "tool-retrieve_project_context",
      toolCallId: "call-rag",
      state: "output-available",
      input: { query: "theorem" },
      output: compactRetrievalOutput,
      title: "Retrieving context",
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

test("citationTargetsFromMessageParts ignores unrelated tool output", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "tool-list_project_documents",
      toolCallId: "call-list",
      state: "output-available",
      input: {},
      output: [{ id: "doc-1", title: "Alpha Notes", status: "fully_indexed" }],
      title: "Listing documents",
    },
  ]);

  assert.deepEqual(targets, []);
});

test("citationTargetsFromMessageParts ignores retrieve_project_context output without data part", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "tool-retrieve_project_context",
      toolCallId: "call-rag",
      state: "output-available",
      input: { query: "theorem" },
      output: compactRetrievalOutput,
      title: "Retrieving context",
    },
  ]);

  assert.deepEqual(targets, []);
});

test("citationTargetsFromMessageParts keeps page anchors without drawable regions", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "data-rag-sources",
      id: "call-rag",
      data: {
        toolCallId: "call-rag",
        sources: [
          {
            sourceId: "doc-1:chunk:chunk_002",
            sourceRef: "chunk_002",
            documentId: "doc-1",
            documentRef: "D1",
            documentTitle: "Alpha Notes",
            chunkId: "chunk_002",
            citationId: "doc-1:chunk:chunk_002",
            title: "Alpha Notes",
            pageIndices: [],
            markdownStartLine: null,
            markdownEndLine: null,
            line_regions: [
              {
                page_index: 3,
                bbox_2d: null,
                global_line_index: 10,
              },
            ],
            pdf_regions: [],
            snippet: null,
          },
        ],
      },
    },
  ]);

  assert.deepEqual(
    targets.map((target) => target.pageIndices),
    [[3]],
  );
  assert.deepEqual(
    targets.map((target) => target.regions),
    [[]],
  );
});

test("catalog and detail statement sources share target mapping", () => {
  const catalogTargets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      document_title: "Current Notes",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
      system_number: "T4.5",
      aliases: ["Theorem 4.5", "4.5", "T4.5"],
      page_indices: [2],
      line_regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
      pdf_regions: [{ page_index: 2, bbox_2d: [5, 6, 7, 8] }],
      markdown_start_line: 10,
      markdown_end_line: 12,
    },
  ]);
  const detailTarget = citationTargetFromStatementDetail(
    statementDetailFixture({
      document_id: "doc-current",
      document_title: "Current Notes",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
      system_number: "T4.5",
      aliases: ["Theorem 4.5", "4.5", "T4.5"],
      page_indices: [2],
      line_regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
      pdf_regions: [{ page_index: 2, bbox_2d: [5, 6, 7, 8] }],
      markdown_start_line: 10,
      markdown_end_line: 12,
    }),
  );

  assert.deepEqual(catalogTargets, [detailTarget]);
});

test("statement catalog preserves structured resolver identifiers", () => {
  const [target] = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      document_title: "Current Notes",
      statement_index: 4,
      name: "Theorem 4.5",
      statement_type: "Theorem",
      author_label: "4.5",
      system_number: "T4.5",
      identifiers: [
        {
          kind: "declared_alias",
          normalized_type: "theorem",
          normalized_label: "thm:main",
          display_value: "thm:main",
        },
      ],
      aliases: ["Theorem 4.5", "4.5", "T4.5", "thm:main"],
    },
  ]);

  assert.deepEqual(target.identifiers, [
    {
      kind: "declared_alias",
      normalizedLabel: "thm:main",
    },
  ]);
});

test("statement catalog and detail adapters reject malformed identities", () => {
  assert.deepEqual(
    citationTargetsFromStatementCatalog([
      { document_id: " ", statement_index: 4, name: "Theorem 4.5" },
      {
        document_id: "doc-current",
        statement_index: 4.5,
        name: "Theorem 4.5",
      },
    ]),
    [],
  );

  assert.throws(
    () =>
      citationTargetFromStatementDetail({
        document_id: " ",
        statement_index: 4,
        name: "Theorem 4.5",
      }),
    /Invalid statement citation detail payload/,
  );
  assert.throws(
    () =>
      citationTargetFromStatementDetail({
        document_id: "doc-current",
        statement_index: 4.5,
        name: "Theorem 4.5",
      }),
    /Invalid statement citation detail payload/,
  );
});

test("citationTargetsFromMessageParts maps statement search source statement target only", () => {
  const targets = citationTargetsFromMessageParts([
    {
      type: "data-statement-search-source",
      id: "call-statement",
      data: {
        toolCallId: "call-statement",
        document_id: "doc-1",
        document_title: "Alpha Notes",
        statement_index: 4,
        name: "Lemma 4.4",
        statement_type: "lemma",
        author_label: "4.4",
        system_number: "L4.4",
        identifiers: [
          {
            kind: "author_label",
            normalized_type: "lemma",
            normalized_label: "4.4",
            display_value: "4.4",
          },
        ],
        aliases: ["Lemma 4.4", "4.4", "L4.4"],
        targets: [
          {
            kind: "proof",
            label: "Highlight proof",
            page_indices: [9],
            line_regions: [{ page_index: 9, bbox_2d: [9, 9, 10, 10] }],
            pdf_regions: [],
          },
          {
            kind: "statement",
            label: "Highlight statement",
            page_indices: [2],
            line_regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
            pdf_regions: [{ page_index: 3, bbox_2d: [5, 6, 7, 8] }],
          },
        ],
      },
    },
  ]);

  assert.deepEqual(targets, [
    {
      id: "doc-1:statement:4",
      kind: "statement",
      label: "Lemma 4.4",
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      statementIndex: 4,
      name: "Lemma 4.4",
      statementType: "lemma",
      authorLabel: "4.4",
      systemNumber: "L4.4",
      identifiers: [{ kind: "author_label", normalizedLabel: "4.4" }],
      aliases: ["Lemma 4.4", "4.4", "L4.4"],
      pageIndices: [2],
      markdownStartLine: null,
      markdownEndLine: null,
      regions: [{ page_index: 2, bbox_2d: [1, 2, 3, 4] }],
      snippet: null,
    },
  ]);
});

test("citationTargetsFromMessageParts ignores statement search sources without statement targets", () => {
  const emptyTargetResult = citationTargetsFromMessageParts([
    {
      type: "data-statement-search-source",
      id: "call-statement-empty",
      data: {
        toolCallId: "call-statement-empty",
        document_id: "doc-1",
        document_title: "Alpha Notes",
        statement_index: 4,
        name: "Lemma 4.4",
        targets: [],
      },
    },
  ]);

  const proofOnlyResult = citationTargetsFromMessageParts([
    {
      type: "data-statement-search-source",
      id: "call-statement-proof",
      data: {
        toolCallId: "call-statement-proof",
        document_id: "doc-1",
        document_title: "Alpha Notes",
        statement_index: 4,
        name: "Lemma 4.4",
        targets: [
          {
            kind: "proof",
            label: "Highlight proof",
            page_indices: [9],
            line_regions: [{ page_index: 9, bbox_2d: [9, 9, 10, 10] }],
            pdf_regions: [],
          },
        ],
      },
    },
  ]);

  assert.deepEqual(emptyTargetResult, []);
  assert.deepEqual(proofOnlyResult, []);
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

test("statement detail does not hydrate statement target from proof fields", () => {
  const target = citationTargetFromStatementDetail(
    statementDetailFixture({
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
    }),
  );

  assert.equal(target.id, "doc-current:statement:4");
  assert.equal(target.documentTitle, "Current Notes");
  assert.deepEqual(target.pageIndices, []);
  assert.deepEqual(target.regions, []);
  assert.equal(target.markdownStartLine, null);
  assert.equal(target.markdownEndLine, null);
});

test("statement detail filters invalid generated API regions before drawable target", () => {
  const target = citationTargetFromStatementDetail(
    statementDetailFixture({
      page_indices: [],
      line_regions: [
        { page_index: -1, bbox_2d: [1, 2, 3, 4] },
        { page_index: 1, bbox_2d: [5, 2, 3, 4] },
        { page_index: 2, bbox_2d: [1, 2, 1, 4] },
        { page_index: 3, bbox_2d: [1, 2, 3, 4] },
      ],
      pdf_regions: [
        { page_index: -1, bbox_2d: [4, 5, 6, 7] },
        { page_index: 4, bbox_2d: [9, 9, 8, 10] },
        { page_index: 5, bbox_2d: [7, 7, 11, 7] },
      ],
    }),
  );

  assert.deepEqual(target.regions, [{ page_index: 3, bbox_2d: [1, 2, 3, 4] }]);
  assert.deepEqual(target.pageIndices, [3]);
});

test("statement detail keeps decoded line anchors as page fallback only", () => {
  const target = citationTargetFromStatementDetail(
    statementDetailFixture({
      page_indices: [],
      line_regions: [
        { page_index: -1, bbox_2d: null, global_line_index: 10 },
        { page_index: 7, bbox_2d: null, global_line_index: 20 },
      ],
      pdf_regions: [
        { page_index: -1, bbox_2d: [4, 5, 6, 8] },
        { page_index: 2, bbox_2d: [9, 5, 6, 8] },
        { page_index: 3, bbox_2d: [4, 5, 4, 8] },
      ],
    }),
  );

  assert.deepEqual(target.regions, []);
  assert.deepEqual(target.pageIndices, [7]);
});
