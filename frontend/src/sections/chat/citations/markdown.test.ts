import test from "node:test";
import assert from "node:assert/strict";

import {
  annotateMarkdownWithCitations,
  citationUrlTransform,
} from "@/sections/chat/citations/markdown";
import { citationTargetsFromStatementCatalog } from "@/sections/chat/citations/targets";
import {
  chunkCitationTarget,
  multiChunkTargets,
  retrievalTargets,
} from "@/sections/chat/citations/test-fixtures";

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

test("statement matching skips code and math segments", () => {
  const annotation = annotateMarkdownWithCitations(
    "`Theorem 4.5` and $Theorem 4.5$ then Theorem 4.5.",
    retrievalTargets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "`Theorem 4.5` and $Theorem 4.5$ then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
});

test("statement matching skips existing inline links", () => {
  const annotation = annotateMarkdownWithCitations(
    "[Theorem 4.5](https://example.test) then Theorem 4.5.",
    retrievalTargets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "[Theorem 4.5](https://example.test) then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
});

test("statement matching skips image alt text", () => {
  const annotation = annotateMarkdownWithCitations(
    "![Theorem 4.5](figure.png) then Theorem 4.5.",
    retrievalTargets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "![Theorem 4.5](figure.png) then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
});

test("statement matching skips reference-style links", () => {
  const annotation = annotateMarkdownWithCitations(
    "[Theorem 4.5][thm-45] then Theorem 4.5.",
    retrievalTargets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "[Theorem 4.5][thm-45] then Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
});

test("statement annotation preserves protected spans interleaved with ordinary text", () => {
  const targets = citationTargetsFromStatementCatalog([
    {
      document_id: "doc-current",
      statement_index: 1,
      name: "Theorem 1",
      statement_type: "Theorem",
      author_label: "1",
    },
    {
      document_id: "doc-current",
      statement_index: 2,
      name: "Lemma 2",
      statement_type: "Lemma",
      author_label: "2",
    },
    {
      document_id: "doc-current",
      statement_index: 3,
      name: "Corollary 3",
      statement_type: "Corollary",
      author_label: "3",
    },
    {
      document_id: "doc-current",
      statement_index: 4,
      name: "Proposition 4",
      statement_type: "Proposition",
      author_label: "4",
    },
  ]);
  const markdown =
    "`Theorem 1`, Lemma 2, $Corollary 3$, [Proposition 4](https://example.test), " +
    "![Theorem 1](figure.png), and [Lemma 2][lemma] precede Corollary 3 and Proposition 4.";

  const annotation = annotateMarkdownWithCitations(markdown, targets, {
    currentStatementDocumentId: "doc-current",
  });

  assert.equal(
    annotation.markdown,
    "`Theorem 1`, Lemma 2 [2](citation:doc-current%3Astatement%3A2), $Corollary 3$, " +
      "[Proposition 4](https://example.test), ![Theorem 1](figure.png), and [Lemma 2][lemma] " +
      "precede Corollary 3 [3](citation:doc-current%3Astatement%3A3) and " +
      "Proposition 4 [4](citation:doc-current%3Astatement%3A4).",
  );
});

test("statement annotation inserts many markers in source order with exact spacing", () => {
  const targets = citationTargetsFromStatementCatalog(
    Array.from({ length: 8 }, (_, index) => ({
      document_id: "doc-current",
      statement_index: index + 1,
      name: `Theorem ${index + 1}`,
      statement_type: "Theorem",
      author_label: String(index + 1),
    })),
  );
  const markdown = Array.from(
    { length: 8 },
    (_, index) => `Theorem ${index + 1}`,
  ).join(", then ");

  const annotation = annotateMarkdownWithCitations(markdown, targets, {
    currentStatementDocumentId: "doc-current",
  });

  assert.equal(
    annotation.markdown,
    Array.from(
      { length: 8 },
      (_, index) =>
        `Theorem ${index + 1} [${index + 1}](citation:doc-current%3Astatement%3A${index + 1})`,
    ).join(", then "),
  );
});

test("grouped citation token renders separate chunk citation links", () => {
  const annotation = annotateMarkdownWithCitations(
    "This follows from [citation:chunk_001, chunk_002].",
    multiChunkTargets,
  );

  assert.equal(
    annotation.markdown,
    "This follows from [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002).",
  );
});

test("partially unresolved grouped source token stays literal", () => {
  const annotation = annotateMarkdownWithCitations(
    "Use [source:chunk_001, chunk_999].",
    multiChunkTargets,
  );

  assert.equal(annotation.markdown, "Use [source:chunk_001, chunk_999].");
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

test("ambiguous bare chunk source token is not replaced", () => {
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

  assert.equal(annotation.markdown, "Ambiguous [source:chunk_001].");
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
