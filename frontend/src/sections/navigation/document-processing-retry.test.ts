import test from "node:test";
import assert from "node:assert/strict";

import { documentProcessingRetryIntentsForDocument } from "./document-processing-retry";

test("documentProcessingRetryIntentsForDocument resolves retryable statuses", () => {
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-ocr-ready",
      status: "ocr_ready",
    }),
    [
      { type: "resume-statements", documentId: "doc-ocr-ready" },
      { type: "restart-statements", documentId: "doc-ocr-ready" },
    ],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-ready-to-index",
      status: "ocr_ready",
      rag_indexing_state: null,
      processing_progress: {
        phase: "embedding",
        completed: 0,
        total: 0,
        unit: "chunks",
        message: null,
      },
    }),
    [{ type: "start-indexing", documentId: "doc-ready-to-index" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-statements",
      status: "statement_failed",
    }),
    [
      { type: "resume-statements", documentId: "doc-statements" },
      { type: "restart-statements", documentId: "doc-statements" },
    ],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-statements-pending",
      status: "statements_pending",
      processing_progress: {
        phase: "statement_extraction",
        completed: 10,
        total: 20,
        unit: "parts",
        message: null,
      },
    }),
    [{ type: "resume-statements", documentId: "doc-statements-pending" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-ocr",
      status: "failed",
    }),
    [{ type: "retry-ocr", documentId: "doc-ocr" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-indexing",
      status: "indexing_failed",
      rag_indexing_state: "interrupted",
    }),
    [{ type: "resume-indexing", documentId: "doc-indexing" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-indexing-interrupted",
      status: "indexing_pending",
      rag_indexing_state: "interrupted",
      processing_progress: {
        phase: "embedding",
        completed: 100,
        total: 2_000,
        unit: "chunks",
        message: null,
      },
    }),
    [{ type: "resume-indexing", documentId: "doc-indexing-interrupted" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-queued-expired",
      status: "chunks_pending",
      rag_indexing_state: "interrupted",
      processing_progress: null,
    }),
    [{ type: "resume-indexing", documentId: "doc-queued-expired" }],
  );
});

test("documentProcessingRetryIntentsForDocument ignores statuses without retry actions", () => {
  for (const status of ["chunks_pending", "indexed"] as const) {
    assert.deepEqual(
      documentProcessingRetryIntentsForDocument({
        id: `doc-${status}`,
        status,
      }),
      [],
    );
  }
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-indexing-without-checkpoint",
      status: "indexing_pending",
      rag_indexing_state: "active",
      processing_progress: null,
    }),
    [],
  );
});
