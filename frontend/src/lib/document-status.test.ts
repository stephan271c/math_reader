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
    assert.equal(
      isDocumentProcessing({ status, rag_indexing_state: null }),
      expected.processing,
    );
    assert.equal(isDocumentRetryableFailure({ status }), expected.retryable);
  }
});

test("isDocumentProcessing follows the authoritative indexing lifecycle", () => {
  for (const status of ["indexing_pending", "chunks_pending"] as const) {
    assert.equal(
      isDocumentProcessing({ status, rag_indexing_state: "interrupted" }),
      false,
    );
    assert.equal(
      isDocumentProcessing({ status, rag_indexing_state: "queued" }),
      true,
    );
    assert.equal(
      isDocumentProcessing({ status, rag_indexing_state: "active" }),
      true,
    );
    assert.equal(
      isDocumentProcessing({ status, rag_indexing_state: null }),
      true,
    );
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

test("documentStatusLabelForDocument renders embedding progress as completed chunks", () => {
  assert.equal(
    documentStatusLabelForDocument({
      status: "indexing_pending",
      rag_indexing_state: "active",
      processing_progress: {
        phase: "embedding",
        completed: 5,
        total: 20,
        unit: "chunks",
        message: null,
      },
    }),
    "Embedding 5/20 chunks",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "chunks_pending",
      rag_indexing_state: "queued",
      processing_progress: {
        phase: "embedding",
        completed: 19,
        total: 20,
        unit: "chunks",
        message: null,
      },
    }),
    "Embedding 19/20 chunks",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "indexing_failed",
      processing_progress: {
        phase: "embedding",
        completed: 5,
        total: 20,
        unit: "chunks",
        message: null,
      },
    }),
    "Embedding failed after 5/20 chunks",
  );
});

test("documentStatusLabelForDocument distinguishes ready, interrupted, and unknown indexing", () => {
  assert.equal(
    documentStatusLabelForDocument({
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
    "Ready to index",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "indexing_pending",
      rag_indexing_state: "interrupted",
      processing_progress: {
        phase: "embedding",
        completed: 5,
        total: 20,
        unit: "chunks",
        message: null,
      },
    }),
    "Embedding interrupted after 5/20 chunks",
  );
  assert.equal(
    documentStatusLabelForDocument({
      status: "indexing_pending",
      rag_indexing_state: null,
      processing_progress: {
        phase: "embedding",
        completed: 0,
        total: 0,
        unit: "chunks",
        message: null,
      },
    }),
    "Indexing status unknown",
  );
});

test("documentStatusLabelForDocument ignores progress for unrelated statuses", () => {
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
      rag_indexing_state: "active",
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
