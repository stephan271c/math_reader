import test from "node:test";
import assert from "node:assert/strict";

import { documentProcessingRetryIntentsForDocument } from "./document-processing-retry-intents";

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
});

test("documentProcessingRetryIntentsForDocument ignores statuses without retry actions", () => {
  for (const status of ["indexing_failed", "indexed"] as const) {
    assert.deepEqual(
      documentProcessingRetryIntentsForDocument({
        id: `doc-${status}`,
        status,
      }),
      [],
    );
  }
});
