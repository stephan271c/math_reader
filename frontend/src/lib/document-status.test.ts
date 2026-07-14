import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentStatus } from "@/lib/api/backend";
import {
  documentStatusLabel,
  documentStatusLabelForDocument,
  isDocumentProcessing,
  isDocumentRetryableFailure,
} from "./document-status";

const EXPECTED_DOCUMENT_STATUS_BEHAVIOR = {
  uploaded: {
    label: "Uploaded",
    processing: false,
    retryable: false,
  },
  ocr_pending: {
    label: "OCR pending",
    processing: true,
    retryable: false,
  },
  ocr_ready: {
    label: "OCR complete",
    processing: false,
    retryable: false,
  },
  statements_pending: {
    label: "Extracting statements",
    processing: true,
    retryable: false,
  },
  statements_ready: {
    label: "Statements ready",
    processing: false,
    retryable: false,
  },
  indexing_pending: {
    label: "Indexing",
    processing: true,
    retryable: false,
  },
  chunks_pending: {
    label: "Indexing",
    processing: true,
    retryable: false,
  },
  indexed: {
    label: "Ready",
    processing: false,
    retryable: false,
  },
  failed: {
    label: "OCR failed",
    processing: false,
    retryable: true,
  },
  statement_failed: {
    label: "Statement extraction failed",
    processing: false,
    retryable: true,
  },
  indexing_failed: {
    label: "Indexing failed",
    processing: false,
    retryable: true,
  },
} satisfies Record<
  DocumentStatus,
  { label: string; processing: boolean; retryable: boolean }
>;

test("document status helpers use explicit metadata for every backend status", () => {
  for (const status of Object.keys(
    EXPECTED_DOCUMENT_STATUS_BEHAVIOR,
  ) as DocumentStatus[]) {
    const expected = EXPECTED_DOCUMENT_STATUS_BEHAVIOR[status];

    assert.equal(documentStatusLabel(status), expected.label);
    assert.equal(isDocumentProcessing({ status }), expected.processing);
    assert.equal(isDocumentRetryableFailure({ status }), expected.retryable);
  }
});

test("documentStatusLabelForDocument renders statement extraction progress", () => {
  assert.equal(
    documentStatusLabelForDocument({
      status: "statements_pending",
      processing_progress: {
        phase: "statement_extraction",
        completed: 0,
        total: 15,
        unit: "parts",
        message: null,
      },
    }),
    "Extracting statements 0/15 parts",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "statements_pending",
      processing_progress: {
        phase: "statement_extraction",
        completed: 5,
        total: 15,
        unit: "parts",
        message: null,
      },
    }),
    "Extracting statements 5/15 parts",
  );
});

test("documentStatusLabelForDocument renders missing and failed progress", () => {
  assert.equal(
    documentStatusLabelForDocument({
      status: "statements_pending",
      processing_progress: null,
    }),
    "Preparing statement extraction",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "statements_pending",
      processing_progress: {
        phase: "statement_extraction",
        completed: 5,
        total: null,
        unit: "parts",
        message: null,
      },
    }),
    "Preparing statement extraction",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "statement_failed",
      processing_progress: {
        phase: "statement_extraction",
        completed: 5,
        total: 15,
        unit: "parts",
        message: null,
      },
    }),
    "Statement extraction failed after 5/15 parts",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "indexed",
      processing_progress: null,
    }),
    "Ready",
  );
});

test("documentStatusLabelForDocument ignores progress for non-statement statuses", () => {
  assert.equal(
    documentStatusLabelForDocument({
      status: "failed",
      processing_progress: {
        phase: "statement_extraction",
        completed: 5,
        total: 15,
        unit: "parts",
        message: null,
      },
    }),
    "OCR failed",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "indexing_pending",
      processing_progress: {
        phase: "statement_extraction",
        completed: 5,
        total: 15,
        unit: "parts",
        message: null,
      },
    }),
    "Indexing",
  );
});
