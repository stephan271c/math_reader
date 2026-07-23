import test from "node:test";
import assert from "node:assert/strict";

import {
  decodeRagSourcesData,
  decodeStatementSearchSourceData,
  decodeStatementSearchSourceDataPart,
  lineRegionSchema,
} from "@/sections/chat/citations/contracts";

const validRagSource = {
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
};

const validStatementSearchSource = {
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
};

function withoutKey<T extends Record<string, unknown>, K extends keyof T>(
  value: T,
  key: K,
): Omit<T, K> {
  const copy = { ...value };
  delete copy[key];
  return copy;
}

test("decodeRagSourcesData accepts backend stream chunks with omitted nullable fields", () => {
  const decoded = decodeRagSourcesData({
    toolCallId: "call-rag",
    sources: [validRagSource],
  });

  assert.equal(decoded?.sources[0]?.markdownStartLine, null);
  assert.equal(decoded?.sources[0]?.markdownEndLine, null);
  assert.equal(decoded?.sources[0]?.snippet, null);
});

test("decodeRagSourcesData rejects chunks missing required source refs", () => {
  const missingSourceRef = withoutKey(validRagSource, "sourceRef");
  const missingDocumentRef = withoutKey(validRagSource, "documentRef");

  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [missingSourceRef],
    }),
    null,
  );
  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [missingDocumentRef],
    }),
    null,
  );
});

test("decodeRagSourcesData rejects chunks without a nonblank chunk identity", () => {
  const missingChunkId = withoutKey(validRagSource, "chunkId");

  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [missingChunkId],
    }),
    null,
  );
  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [{ ...validRagSource, chunkId: "   " }],
    }),
    null,
  );
});

test("decodeRagSourcesData rejects malformed numeric and region fields", () => {
  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [{ ...validRagSource, pageIndices: [0, "1"] }],
    }),
    null,
  );
  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [
        {
          ...validRagSource,
          line_regions: [{ page_index: 0, bbox_2d: [1, 2, 3] }],
        },
      ],
    }),
    null,
  );
  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [
        {
          ...validRagSource,
          line_regions: [{ page_index: 0, bbox_2d: [3, 2, 1, 4] }],
        },
      ],
    }),
    null,
  );
  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [
        {
          ...validRagSource,
          pdf_regions: [{ page_index: 0, bbox_2d: [1, 2, 1, 4] }],
        },
      ],
    }),
    null,
  );
  assert.equal(
    decodeRagSourcesData({
      toolCallId: "call-rag",
      sources: [
        {
          ...validRagSource,
          pdf_regions: [{ page_index: -1, bbox_2d: [1, 2, 3, 4] }],
        },
      ],
    }),
    null,
  );
});

test("lineRegionSchema reports paired line-index issues at the missing field", () => {
  const missingLineIndex = lineRegionSchema.safeParse({
    page_index: 0,
    bbox_2d: null,
    block_index: 2,
  });
  assert.equal(missingLineIndex.success, false);
  if (missingLineIndex.success) return;
  assert.deepEqual(missingLineIndex.error.issues, [
    {
      code: "custom",
      message: "block_index and line_index must be provided together",
      path: ["line_index"],
    },
  ]);

  const missingBlockIndex = lineRegionSchema.safeParse({
    page_index: 0,
    bbox_2d: [1, 2, 3, 4],
    line_index: 3,
  });
  assert.equal(missingBlockIndex.success, false);
  if (missingBlockIndex.success) return;
  assert.deepEqual(missingBlockIndex.error.issues, [
    {
      code: "custom",
      message: "block_index and line_index must be provided together",
      path: ["block_index"],
    },
  ]);
});

test("lineRegionSchema reports a missing locator with the existing issue", () => {
  const result = lineRegionSchema.safeParse({
    page_index: 0,
    bbox_2d: null,
  });
  assert.equal(result.success, false);
  if (result.success) return;
  assert.deepEqual(result.error.issues, [
    {
      code: "custom",
      message:
        "line region must include bbox_2d, global_line_index, or block_index/line_index",
      path: [],
    },
  ]);
});

test("decodeStatementSearchSourceData rejects malformed source targets", () => {
  assert.equal(
    decodeStatementSearchSourceData({
      ...validStatementSearchSource,
      targets: [
        {
          kind: "statement",
          label: "Highlight statement",
          page_indices: [2, "3"],
          line_regions: [],
          pdf_regions: [],
        },
      ],
    }),
    null,
  );
});

test("decodeStatementSearchSourceData rejects a malformed statement identity", () => {
  assert.equal(
    decodeStatementSearchSourceData({
      ...validStatementSearchSource,
      statement_index: 4.5,
    }),
    null,
  );
});

test("decodeStatementSearchSourceDataPart owns statement search source part decoding", () => {
  assert.deepEqual(
    decodeStatementSearchSourceDataPart({
      type: "data-statement-search-source",
      id: "call-statement",
      data: validStatementSearchSource,
    }),
    validStatementSearchSource,
  );
  assert.equal(
    decodeStatementSearchSourceDataPart({
      type: "text",
      data: validStatementSearchSource,
    }),
    null,
  );
  assert.equal(
    decodeStatementSearchSourceDataPart({
      type: "data-statement-search-source",
      id: "call-statement",
      data: {
        ...validStatementSearchSource,
        targets: [
          {
            kind: "statement",
            label: "Highlight statement",
            page_indices: [2, "3"],
            line_regions: [],
            pdf_regions: [],
          },
        ],
      },
    }),
    null,
  );
});
