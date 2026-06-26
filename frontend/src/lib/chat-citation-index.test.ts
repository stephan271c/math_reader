import test from "node:test";
import assert from "node:assert/strict";

import { CitationIndex } from "@/lib/chat-citation-index";
import { chunkCitationTarget } from "@/lib/chat-citation-test-fixtures";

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
