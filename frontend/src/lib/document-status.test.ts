import test from "node:test";
import assert from "node:assert/strict";

import type { ProjectDocumentProcessingStatusRead } from "@/lib/api-client/types.gen";
import {
  documentStatusLabelForDocument,
  isDocumentProcessing,
  isDocumentRetryableFailure,
} from "./document-status";

function status(
  overrides: Partial<ProjectDocumentProcessingStatusRead> = {},
): ProjectDocumentProcessingStatusRead {
  return {
    completed: 0,
    failure: null,
    phase: "uploaded",
    total: null,
    ...overrides,
  };
}

test("provider recovery shows waiting and concurrency while remaining active", () => {
  const processing_status = status({
    phase: "statement_extraction",
    completed: 14,
    total: 16,
    provider_recovery: {
      mode: "throttled",
      concurrency: 1,
      limit: 7,
      retry_after_seconds: 60,
    },
  });
  assert.equal(isDocumentProcessing({ processing_status }), true);
  assert.equal(isDocumentRetryableFailure({ processing_status }), false);
  assert.equal(
    documentStatusLabelForDocument({ processing_status }),
    "Provider rate limited · waiting 60s · concurrency 1/7 · 14/16 parts",
  );
  processing_status.provider_recovery = {
    mode: "recovering",
    concurrency: 3,
    limit: 7,
  };
  assert.equal(
    documentStatusLabelForDocument({ processing_status }),
    "Recovering from rate limit · concurrency 3/7 · 14/16 parts",
  );
  processing_status.failure = "failed";
  assert.equal(
    documentStatusLabelForDocument({ processing_status }),
    "Statement extraction failed after 14/16 parts",
  );
});

test("document status helpers classify compact processing states", () => {
  const cases = [
    [status(), false, false],
    [status({ phase: "ocr" }), true, false],
    [status({ phase: "ocr", completed: 5, total: 5 }), false, false],
    [status({ phase: "statement_extraction" }), true, false],
    [status({ phase: "embedding" }), true, false],
    [status({ phase: "ready" }), false, false],
    [status({ phase: "ocr", failure: "failed" }), false, true],
    [status({ phase: "statement_extraction", failure: "failed" }), false, true],
    [status({ phase: "embedding", failure: "failed" }), false, true],
    [status({ phase: "embedding", failure: "interrupted" }), false, false],
  ] as const;

  for (const [processingStatus, processing, retryable] of cases) {
    const document = { processing_status: processingStatus };
    assert.equal(isDocumentProcessing(document), processing);
    assert.equal(isDocumentRetryableFailure(document), retryable);
  }
});

test("documentStatusLabelForDocument renders statement extraction progress", () => {
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({
        phase: "statement_extraction",
        completed: 0,
        total: 15,
      }),
    }),
    "Extracting statements 0/15 parts",
  );
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({
        phase: "statement_extraction",
        completed: 5,
        total: 15,
      }),
    }),
    "Extracting statements 5/15 parts",
  );
});

test("documentStatusLabelForDocument renders missing and failed progress", () => {
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({ phase: "statement_extraction" }),
    }),
    "Preparing statement extraction",
  );
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({
        phase: "statement_extraction",
        completed: 5,
        total: 15,
        failure: "failed",
      }),
    }),
    "Statement extraction failed after 5/15 parts",
  );
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({ phase: "ready" }),
    }),
    "Ready",
  );
});

test("documentStatusLabelForDocument renders embedding progress as completed chunks", () => {
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({
        phase: "embedding",
        completed: 5,
        total: 20,
      }),
    }),
    "Embedding 5/20 chunks",
  );
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({
        phase: "embedding",
        completed: 19,
        total: 20,
      }),
    }),
    "Embedding 19/20 chunks",
  );
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({
        phase: "embedding",
        completed: 5,
        total: 20,
        failure: "failed",
      }),
    }),
    "Embedding failed after 5/20 chunks",
  );
});

test("documentStatusLabelForDocument distinguishes complete and interrupted phases", () => {
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({ phase: "ocr", completed: 2, total: 2 }),
    }),
    "OCR complete",
  );
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({
        phase: "embedding",
        completed: 5,
        total: 20,
        failure: "interrupted",
      }),
    }),
    "Embedding interrupted after 5/20 chunks",
  );
  assert.equal(
    documentStatusLabelForDocument({
      processing_status: status({ phase: "embedding" }),
    }),
    "Indexing",
  );
});
