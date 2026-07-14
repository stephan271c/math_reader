import test from "node:test";
import assert from "node:assert/strict";

import {
  documentDisplayLabels,
  fallbackSourceRow,
  sourceTokenMarkdown,
  sourceRowTargetLabel,
  sourceRowTargetLabels,
} from "@/sections/chat/citations/labels";
import {
  chunkCitationTarget,
  retrievalTargets,
  statementCitationTarget,
} from "@/sections/chat/citations/test-fixtures";
import type { CitationTarget } from "@/sections/chat/citations/targets";

test("fallback source row appears when chunks exist without source tokens", () => {
  const row = fallbackSourceRow(retrievalTargets, {
    explicitChunkTargetIds: [],
  });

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

test("fallback source row keeps chunks when a bare chunk source token is ambiguous", () => {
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
  const row = fallbackSourceRow(targets, { explicitChunkTargetIds: [] });

  assert.equal(row?.label, "Sources");
  assert.deepEqual(
    row?.targets.map((target) => target.id),
    ["doc-1:chunk:chunk_001", "doc-2:chunk:chunk_001"],
  );
});

test("source token labels include ordinals when document titles are duplicated", () => {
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
  const labels = documentDisplayLabels(targets);

  assert.equal(
    sourceTokenMarkdown(targets[2], 2, labels),
    "[Paper (D2, chunk 1)](citation:doc-2%3Achunk%3Achunk_001)",
  );
  assert.equal(
    sourceTokenMarkdown(targets[3], 3, labels),
    "[Paper (D2): Theorem 4.5](citation:doc-2%3Astatement%3A4)",
  );
});
