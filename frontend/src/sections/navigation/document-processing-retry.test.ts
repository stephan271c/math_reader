import test from "node:test";
import assert from "node:assert/strict";

import { documentProcessingRetryIntentsForDocument } from "./document-processing-retry";

test("metadata recovery stays in the background without changing statement retry", () => {
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "enriched-document",
      metadata_status: "failed",
      processing_status: {
        phase: "ready",
        completed: 0,
        total: null,
        failure: null,
      },
    }),
    [],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "both-failed",
      metadata_status: "failed",
      processing_status: {
        phase: "statement_extraction",
        completed: 0,
        total: null,
        failure: "failed",
      },
    }),
    [{ type: "resume-statements", documentId: "both-failed" }],
  );
});

test("documentProcessingRetryIntentsForDocument resolves retryable statuses", () => {
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-uploaded",
      processing_status: {
        phase: "uploaded",
        completed: 0,
        total: null,
        failure: null,
      },
    }),
    [{ type: "process-pdf", documentId: "doc-uploaded" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-ocr-ready",
      processing_status: {
        phase: "ocr",
        completed: 1,
        total: 1,
        failure: null,
      },
    }),
    [{ type: "resume-statements", documentId: "doc-ocr-ready" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-ready-to-index",
      processing_status: {
        phase: "ocr",
        completed: 0,
        total: 0,
        failure: null,
      },
    }),
    [{ type: "resume-statements", documentId: "doc-ready-to-index" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-statements",
      processing_status: {
        phase: "statement_extraction",
        completed: 0,
        total: null,
        failure: "failed",
      },
    }),
    [{ type: "resume-statements", documentId: "doc-statements" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-statements-pending",
      processing_status: {
        phase: "statement_extraction",
        completed: 10,
        total: 20,
        failure: "interrupted",
      },
    }),
    [{ type: "resume-statements", documentId: "doc-statements-pending" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-ocr",
      processing_status: {
        phase: "ocr",
        completed: 0,
        total: null,
        failure: "failed",
      },
    }),
    [{ type: "retry-ocr", documentId: "doc-ocr" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-indexing",
      processing_status: {
        phase: "embedding",
        completed: 0,
        total: null,
        failure: "interrupted",
      },
    }),
    [{ type: "resume-indexing", documentId: "doc-indexing" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-indexing-interrupted",
      processing_status: {
        phase: "embedding",
        completed: 100,
        total: 2_000,
        failure: "interrupted",
      },
    }),
    [{ type: "resume-indexing", documentId: "doc-indexing-interrupted" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-indexing-failed",
      processing_status: {
        phase: "embedding",
        completed: 100,
        total: 2_000,
        failure: "failed",
      },
    }),
    [{ type: "resume-indexing", documentId: "doc-indexing-failed" }],
  );
});

test("documentProcessingRetryIntentsForDocument ignores statuses without retry actions", () => {
  for (const phase of ["embedding", "ready"] as const) {
    assert.deepEqual(
      documentProcessingRetryIntentsForDocument({
        id: `doc-${phase}`,
        processing_status: {
          phase,
          completed: 0,
          total: null,
          failure: null,
        },
      }),
      [],
    );
  }
});
