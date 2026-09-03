import test from "node:test";
import assert from "node:assert/strict";

import { CitationIndex } from "@/sections/chat/citations/citation-index";
import {
  chunkCitationTarget,
  statementCitationTarget,
} from "@/sections/chat/citations/test-fixtures";

test("CitationIndex resolves document-qualified ids, unique source refs, and unique bare chunk ids", () => {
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
    chunkCitationTarget({
      documentId: "doc-3",
      documentTitle: "Gamma Notes",
      chunkId: "chunk_unique",
      pageIndices: [2],
      snippet: "Only chunk",
    }),
  ];
  const index = new CitationIndex(targets);

  assert.deepEqual(index.chunkTargets, targets);
  assert.deepEqual(index.chunkTargetsByChunkId.get("chunk_unique"), [
    targets[2],
  ]);

  assert.equal(
    index.resolveSourceRef("doc-2:chunk:chunk_026")?.documentId,
    "doc-2",
  );
  assert.equal(index.resolveSourceRef("D2:chunk_026")?.documentId, "doc-2");
  assert.equal(index.resolveSourceRef("chunk_026"), null);
  assert.equal(index.resolveSourceRef("chunk_unique")?.documentId, "doc-3");
  assert.deepEqual(
    Array.from(index.documentLabels.values()).map((label) => label.label),
    ["Alpha Notes", "Beta Notes", "Gamma Notes"],
  );
});

test("CitationIndex rejects duplicate source refs and typo document-qualified ids", () => {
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
  const index = new CitationIndex(targets);

  assert.equal(index.resolveSourceRef("D1:chunk_026"), null);
  assert.equal(index.resolveSourceRef("doc-typo:chunk:chunk_026"), null);
});

test("CitationIndex resolves each statement candidate by its source ref", () => {
  const first = statementCitationTarget({
    documentId: "doc-1",
    statementIndex: 4,
    name: "Theorem 4.5",
    sourceRef: "statement-candidate-1",
  });
  const second = statementCitationTarget({
    documentId: "doc-1",
    statementIndex: 7,
    name: "Theorem 4.5",
    sourceRef: "statement-candidate-2",
  });
  const index = new CitationIndex([first, second]);

  assert.equal(index.resolveSourceRef("statement-candidate-1"), first);
  assert.equal(index.resolveSourceRef("statement-candidate-2"), second);
});
