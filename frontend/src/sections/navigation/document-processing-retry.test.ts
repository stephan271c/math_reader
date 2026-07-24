import test from "node:test";
import assert from "node:assert/strict";

import { documentProcessingRetryIntentsForDocument } from "./document-processing-retry";

test("documentProcessingRetryIntentsForDocument resolves retryable statuses", () => {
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
      id: "doc-ocr",
      status: "failed",
    }),
    [{ type: "retry-ocr", documentId: "doc-ocr" }],
  );
  assert.deepEqual(
    documentProcessingRetryIntentsForDocument({
      id: "doc-indexing",
      status: "indexing_failed",
    }),
    [{ type: "retry-indexing", documentId: "doc-indexing" }],
  );
});

test("documentProcessingRetryIntentsForDocument ignores statuses without retry actions", () => {
  for (const status of [
    "chunks_pending",
    "indexing_pending",
    "indexed",
  ] as const) {
    assert.deepEqual(
      documentProcessingRetryIntentsForDocument({
        id: `doc-${status}`,
        status,
      }),
      [],
    );
  }
});
