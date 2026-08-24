import assert from "node:assert/strict";
import test from "node:test";

import { zPublicStatementMentionAnnotationsData } from "@/lib/api-client/zod.gen";
import {
  documentStatementCitationTargetIngressSchema,
  pdfChatDataPartSchemas,
  ragSourcesDataSchema,
  statementMentionAnnotationsDataSchema,
  statementSearchSourceDataSchema,
} from "@/sections/chat/citations/contracts";

test("citation data boundaries are composed from generated OpenAPI validators", () => {
  assert.equal(
    statementMentionAnnotationsDataSchema,
    zPublicStatementMentionAnnotationsData,
  );
  assert.equal(
    pdfChatDataPartSchemas["statement-mention-annotations"],
    zPublicStatementMentionAnnotationsData,
  );
  assert.deepEqual(Object.keys(pdfChatDataPartSchemas).toSorted(), [
    "external-source-tool-result",
    "project-documents-result",
    "rag-sources",
    "read-file-result",
    "statement-mention-annotations",
    "statement-search-source",
  ]);
});

test("closed statement annotations reject removed transport and provenance fields", () => {
  const currentOccurrence = {
    text_part_index: 0,
    start_utf16: 0,
    end_utf16: 9,
    overlap_group: null,
    statement_index: 4,
    statement_name: "Lemma 4.4",
  };

  assert.equal(
    statementMentionAnnotationsDataSchema.safeParse({
      occurrences: [currentOccurrence],
    }).success,
    true,
  );
  assert.equal(
    statementMentionAnnotationsDataSchema.safeParse({
      occurrences: [currentOccurrence],
      storage_schema_version: 3,
    }).success,
    false,
  );
  assert.equal(
    statementMentionAnnotationsDataSchema.safeParse({
      occurrences: [
        {
          ...currentOccurrence,
          resolution: {
            ambiguous: false,
            method: "exact",
            matched_alias: "Lemma 4.4",
          },
        },
      ],
    }).success,
    false,
  );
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
