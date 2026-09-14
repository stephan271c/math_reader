import assert from "node:assert/strict";
import test from "node:test";

import { zPublicStatementMentionAnnotationsData } from "@/lib/api-client/zod.gen";
import {
  documentStatementCitationTargetIngressSchema,
  EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
  externalSourceToolDisplayDataSchema,
  pdfChatDataPartSchemas,
  ragSourcesDataSchema,
  readFileDisplayDataSchema,
  statementMentionAnnotationsDataSchema,
  statementSearchSourceDataSchema,
} from "@/sections/chat/citations/contracts";

const locatedEntry = {
  source: "stacks" as const,
  source_key: "synthetic-lemma.tex",
  title: "Synthetic Lemma",
  canonical_url: "https://stacks.math.columbia.edu/tag/ZT01",
  section: "ZT01",
  content: "Synthetic lemma fixture text.",
  previewMarkdown: "**Synthetic lemma.** Fixture text.",
  sourceRef: "ext_001",
};

test("Wikipedia citation ingress requires its own trusted host and permits retained unlocated evidence", () => {
  const wikipedia = {
    ...locatedEntry,
    source: "wikipedia",
    canonical_url: "https://en.wikipedia.org/wiki/Synthetic_topic_alpha",
  };
  for (const sourceRef of ["ext_001", undefined]) {
    assert.equal(
      externalSourceToolDisplayDataSchema.safeParse({
        entries: [{ ...wikipedia, sourceRef }],
        source_statuses: [],
      }).success,
      true,
    );
  }
  for (const canonical_url of [
    "https://ncatlab.org/nlab/show/synthetic+topic+alpha",
    "https://en.wikipedia.org.evil.test/wiki/Synthetic_topic_alpha",
    "http://en.wikipedia.org/wiki/Synthetic_topic_alpha",
    "https://user@en.wikipedia.org/wiki/Synthetic_topic_alpha",
  ]) {
    assert.equal(
      externalSourceToolDisplayDataSchema.safeParse({
        entries: [{ ...wikipedia, canonical_url }],
        source_statuses: [],
      }).success,
      false,
    );
  }
});

test("citation data boundaries are composed from generated OpenAPI validators", () => {
  assert.notEqual(
    statementMentionAnnotationsDataSchema,
    zPublicStatementMentionAnnotationsData,
  );
  assert.equal(
    pdfChatDataPartSchemas["statement-mention-annotations"],
    statementMentionAnnotationsDataSchema,
  );
  assert.deepEqual(Object.keys(pdfChatDataPartSchemas).toSorted(), [
    "citation-exclusions",
    "external-source-tool-result",
    "rag-sources",
    "read-file-result",
    "saved-artifact-result",
    "statement-mention-annotations",
    "statement-search-source",
  ]);
});

test("read-file ingress accepts one exact-range source and rejects mismatched ranges", () => {
  const display = {
    document_title: "Notes",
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
      title: "Notes",
      startLine: 20,
      endLine: 29,
      regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    },
  };

  assert.equal(readFileDisplayDataSchema.safeParse(display).success, true);
  assert.equal(
    readFileDisplayDataSchema.safeParse({
      ...display,
      requested_start_line: 0,
    }).success,
    false,
  );
  assert.equal(
    readFileDisplayDataSchema.safeParse({
      ...display,
      source: { ...display.source, endLine: 30 },
    }).success,
    false,
  );
  assert.equal(
    readFileDisplayDataSchema.safeParse({
      ...display,
      source: { ...display.source, regions: [] },
    }).success,
    false,
  );
});

test("external citation ingress accepts bounded Markdown with trusted source identity", () => {
  assert.equal(EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS, 50_000);
  assert.equal(
    externalSourceToolDisplayDataSchema.safeParse({
      entries: [locatedEntry],
      source_statuses: [],
    }).success,
    true,
  );
  for (const entry of [
    { ...locatedEntry, canonical_url: "javascript:alert(1)" },
    {
      ...locatedEntry,
      canonical_url: "https://stacks.math.columbia.edu.evil.test/tag/ZT01",
    },
  ]) {
    assert.equal(
      externalSourceToolDisplayDataSchema.safeParse({
        entries: [entry],
        source_statuses: [],
      }).success,
      false,
    );
  }
  assert.equal(
    externalSourceToolDisplayDataSchema.safeParse({
      entries: [
        {
          ...locatedEntry,
          sourceRef: undefined,
          previewMarkdown: undefined,
        },
      ],
      source_statuses: [],
    }).success,
    false,
  );
  assert.equal(
    externalSourceToolDisplayDataSchema.safeParse({
      entries: [locatedEntry, { ...locatedEntry, source_key: "other.tex" }],
      source_statuses: [],
    }).success,
    false,
  );
  assert.equal(
    externalSourceToolDisplayDataSchema.safeParse({
      entries: [
        {
          ...locatedEntry,
          source: "arxiv",
          sourceRef: "unsupported",
        },
      ],
      source_statuses: [],
    }).success,
    false,
  );
  for (const field of ["content", "previewMarkdown"] as const) {
    assert.equal(
      externalSourceToolDisplayDataSchema.safeParse({
        entries: [
          {
            ...locatedEntry,
            [field]: "x".repeat(
              EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
            ),
          },
        ],
        source_statuses: [],
      }).success,
      true,
    );
    assert.equal(
      externalSourceToolDisplayDataSchema.safeParse({
        entries: [
          {
            ...locatedEntry,
            [field]: "x".repeat(
              EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS + 1,
            ),
          },
        ],
        source_statuses: [],
      }).success,
      false,
    );
  }
  assert.equal(
    externalSourceToolDisplayDataSchema.safeParse({
      entries: [{ ...locatedEntry, previewMarkdown: " \n\t " }],
      source_statuses: [],
    }).success,
    false,
  );
});

test("current statement annotations parse", () => {
  const completeStatement = `**Lemma 4.4.** ${"Complete Markdown statement. ".repeat(80)}`;
  const currentOccurrence = {
    text_part_index: 0,
    start_utf16: 0,
    end_utf16: 9,
    overlap_group: null,
    statement_index: 4,
    statement_name: "Lemma 4.4",
    snippet: completeStatement,
  };

  assert.equal(
    statementMentionAnnotationsDataSchema.safeParse({
      occurrences: [currentOccurrence],
    }).success,
    true,
  );
  const parsed = statementMentionAnnotationsDataSchema.parse({
    occurrences: [currentOccurrence],
  });
  assert.equal(parsed.occurrences[0]?.snippet, completeStatement);
});

test("statement and RAG citation ingress preserve complete Markdown", () => {
  const completeMarkdown = `**Source.** ${"Unbounded Markdown content. ".repeat(80)}`;
  const statement = statementSearchSourceDataSchema.parse({
    citationId: "doc-1:statement:1",
    documentId: "doc-1",
    title: "Notes",
    statementIndex: 1,
    name: "Lemma 1",
    regions: [],
    snippet: completeMarkdown,
  });
  const rag = ragSourcesDataSchema.parse({
    sources: [
      {
        citationId: "doc-1:chunk:chunk-1",
        sourceRef: "chunk-1",
        documentId: "doc-1",
        title: "Notes",
        chunkId: "chunk-1",
        regions: [],
        snippet: completeMarkdown,
        companions: [],
      },
    ],
  });

  assert.equal(statement.snippet, completeMarkdown);
  assert.equal(rag.sources[0]?.snippet, completeMarkdown);
});

test("generated statement citation validation rejects malformed geometry", () => {
  const result = statementSearchSourceDataSchema.safeParse({
    citationId: "doc-1:statement:1",
    documentId: "doc-1",
    title: "Notes",
    statementIndex: 1,
    name: "Lemma 1",
    regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: "bad", y1: 4 } }],
  });

  assert.equal(result.success, false);
});

test("citation ingress rejects reversed and zero-area rectangles", () => {
  for (const rect of [
    { x0: 4, y0: 2, x1: 1, y1: 8 },
    { x0: 1, y0: 2, x1: 1, y1: 8 },
    { x0: 1, y0: 8, x1: 4, y1: 2 },
  ]) {
    assert.equal(
      statementSearchSourceDataSchema.safeParse({
        citationId: "doc-1:statement:1",
        documentId: "doc-1",
        title: "Notes",
        statementIndex: 1,
        name: "Lemma 1",
        regions: [{ page_index: 0, rect }],
      }).success,
      false,
    );
  }
});

test("statement-target ingress uses the same positive-area rectangle authority", () => {
  const result = documentStatementCitationTargetIngressSchema.safeParse({
    document_id: "00000000-0000-4000-8000-000000000001",
    name: "Lemma 1",
    regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 1, y1: 4 } }],
    statement_index: 1,
  });

  assert.equal(result.success, false);
});

test("generated RAG validation retains companion identity and nullable snippet", () => {
  const result = ragSourcesDataSchema.safeParse({
    sources: [
      {
        citationId: "doc-1:chunk:chunk-1",
        sourceRef: "chunk-1",
        documentId: "doc-1",
        title: "Alpha Notes",
        chunkId: "chunk-1",
        regions: [{ page_index: 1, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
        snippet: null,
        companions: [
          {
            statementIndex: 45,
            name: "Theorem 4.5",
            partKind: "proof",
            regions: [{ page_index: 7, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          },
        ],
      },
    ],
  });

  assert.equal(result.success, true);
  if (!result.success) return;
  assert.equal(result.data.sources[0]?.snippet, null);
  assert.equal(result.data.sources[0]?.companions[0]?.partKind, "proof");
});
