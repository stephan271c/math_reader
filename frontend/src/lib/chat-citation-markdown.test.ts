import test from "node:test";
import assert from "node:assert/strict";

import {
  annotateMarkdownWithCitations,
  citationUrlTransform,
} from "@/lib/chat-citation-markdown";
import { citationTargetsFromStatementCatalog } from "@/lib/chat-citation-targets";
import {
  chunkCitationTarget,
  multiChunkTargets,
  retrievalTargets,
  statementCitationTarget,
} from "@/lib/chat-citation-test-fixtures";
import type { CitationTarget } from "@/lib/chat-citation-targets";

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

test("statement names get first inline marker case-insensitively", () => {
  const annotation = annotateMarkdownWithCitations(
    "theorem 4.5 implies the result. Theorem 4.5 is reused.",
    retrievalTargets,
    { currentStatementDocumentId: "doc-1" },
  );

  assert.equal(
    annotation.markdown,
    "theorem 4.5 [2](citation:doc-1%3Astatement%3A4) implies the result. Theorem 4.5 is reused.",
  );
});

test("statement names match with flexible whitespace", () => {
  const annotation = annotateMarkdownWithCitations(
    "Use THEOREM    4.5 now.",
    retrievalTargets,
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
  const systemNumberAnnotation = annotateMarkdownWithCitations(
    "Use Theorem T4.5.",
    retrievalTargets,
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
  const wrongLabel = annotateMarkdownWithCitations(
    "Use Theorem 4.6.",
    retrievalTargets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );
  const bareLabel = annotateMarkdownWithCitations("Use 4.5.", retrievalTargets, {
    currentStatementDocumentId: "doc-1",
  });
  const bareSystemLabel = annotateMarkdownWithCitations(
    "Use T4.5.",
    retrievalTargets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );
  const internalStatementIndex = annotateMarkdownWithCitations(
    "Use Theorem 4.",
    retrievalTargets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );

  assert.equal(wrongLabel.markdown, "Use Theorem 4.6.");
  assert.equal(bareLabel.markdown, "Use 4.5.");
  assert.equal(bareSystemLabel.markdown, "Use T4.5.");
  assert.equal(internalStatementIndex.markdown, "Use Theorem 4.");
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

test("explicit source token for statement renders document title and statement name", () => {
  const annotation = annotateMarkdownWithCitations(
    "Source: [source:doc-1:statement:4]",
    retrievalTargets,
  );

  assert.equal(
    annotation.markdown,
    "Source: [Alpha Notes: Theorem 4.5](citation:doc-1%3Astatement%3A4)",
  );
});

test("statement name citations do not suppress chunk source row", () => {
  const annotation = annotateMarkdownWithCitations(
    "Use Theorem 4.5.",
    retrievalTargets,
    {
      currentStatementDocumentId: "doc-1",
    },
  );

  assert.equal(
    annotation.markdown,
    "Use Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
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
