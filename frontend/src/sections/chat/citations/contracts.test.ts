import assert from "node:assert/strict";
import test from "node:test";

import {
  citationPreferredTargetSchema,
  lineRegionSchema,
  ragSourcesDataSchema,
  statementMentionAnnotationsDataSchema,
  statementSearchSourceDataSchema,
} from "@/sections/chat/citations/contracts";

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

test("preferred citation targets admit exactly one bounded geometry channel", () => {
  assert.equal(
    citationPreferredTargetSchema.safeParse({
      kind: "lines",
      regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    }).success,
    true,
  );
  assert.equal(
    citationPreferredTargetSchema.safeParse({
      kind: "pdf",
      pageIndices: [2],
      regions: [],
    }).success,
    true,
  );
  assert.equal(
    citationPreferredTargetSchema.safeParse({
      kind: "lines",
      regions: [],
    }).success,
    false,
  );
  assert.equal(
    citationPreferredTargetSchema.safeParse({
      kind: "pdf",
      pageIndices: [],
      regions: [],
    }).success,
    false,
  );
  assert.equal(
    citationPreferredTargetSchema.safeParse({
      kind: "lines",
      regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
      pageIndices: [0],
    }).success,
    false,
  );
});

test("statement mention annotations reject public resolution diagnostics", () => {
  const occurrence = {
    text_part_index: 0,
    start_utf16: 0,
    end_utf16: 5,
    overlap_group: null,
    statement_index: 2,
    statement_name: "Lemma 2",
  };
  assert.equal(
    statementMentionAnnotationsDataSchema.safeParse({
      occurrences: [occurrence],
    }).success,
    true,
  );
  assert.equal(
    statementMentionAnnotationsDataSchema.safeParse({
      occurrences: [{ ...occurrence, resolution: { method: "exact" } }],
    }).success,
    false,
  );
});

test("citation display bounds count Unicode code points instead of UTF-16 units", () => {
  const symbol = "𝛑";
  const statement = {
    citationId: "doc-1:statement:1",
    documentId: "doc-1",
    title: symbol.repeat(160),
    statementIndex: 1,
    name: symbol.repeat(160),
    target: { kind: "pdf", pageIndices: [0], regions: [] },
    snippet: symbol.repeat(800),
  };
  assert.equal(
    statementSearchSourceDataSchema.safeParse(statement).success,
    true,
  );
  assert.equal(
    statementSearchSourceDataSchema.safeParse({
      ...statement,
      title: symbol.repeat(161),
    }).success,
    false,
  );
  assert.equal(
    statementSearchSourceDataSchema.safeParse({
      ...statement,
      snippet: symbol.repeat(801),
    }).success,
    false,
  );

  const ragSource = {
    citationId: "doc-1:chunk:chunk-1",
    sourceRef: "chunk-1",
    documentId: "doc-1",
    title: symbol.repeat(160),
    chunkId: "chunk-1",
    target: { kind: "pdf", pageIndices: [0], regions: [] },
    snippet: symbol.repeat(320),
  };
  assert.equal(
    ragSourcesDataSchema.safeParse({ sources: [ragSource] }).success,
    true,
  );
  assert.equal(
    ragSourcesDataSchema.safeParse({
      sources: [{ ...ragSource, snippet: symbol.repeat(321) }],
    }).success,
    false,
  );
});

test("RAG companion targets retain part identity and allow missing geometry", () => {
  const result = ragSourcesDataSchema.safeParse({
    sources: [
      {
        citationId: "doc-1:chunk:chunk-1",
        sourceRef: "chunk-1",
        documentId: "doc-1",
        title: "Alpha Notes",
        chunkId: "chunk-1",
        target: { kind: "pdf", pageIndices: [1], regions: [] },
        snippet: "Theorem statement",
        companions: [
          {
            statementIndex: 45,
            name: "Theorem 4.5",
            partKind: "proof",
            target: {
              kind: "pdf",
              pageIndices: [7],
              regions: [{ page_index: 7, bbox_2d: [1, 2, 3, 4] }],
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
  });

  assert.equal(result.success, true);
  if (!result.success) return;
  assert.equal(result.data.sources[0]?.citationId, "doc-1:chunk:chunk-1");
  assert.deepEqual(
    result.data.sources[0]?.companions?.map((companion) => ({
      statementIndex: companion.statementIndex,
      name: companion.name,
      partKind: companion.partKind,
      target: companion.target,
    })),
    [
      {
        statementIndex: 45,
        name: "Theorem 4.5",
        partKind: "proof",
        target: {
          kind: "pdf",
          pageIndices: [7],
          regions: [{ page_index: 7, bbox_2d: [1, 2, 3, 4] }],
        },
      },
      {
        statementIndex: 46,
        name: "Lemma 4.6",
        partKind: "statement",
        target: null,
      },
    ],
  );
});
