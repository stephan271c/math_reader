import test from "node:test";
import assert from "node:assert/strict";

import {
  documentStatusLabel,
  isDocumentProcessing,
  isDocumentRetryableFailure,
} from "./document-status";

test("isDocumentRetryableFailure identifies retryable failed documents", () => {
  assert.equal(isDocumentRetryableFailure({ status: "failed" }), true);
  assert.equal(isDocumentRetryableFailure({ status: "statement_failed" }), true);
  assert.equal(isDocumentRetryableFailure({ status: "indexing_failed" }), true);
  assert.equal(isDocumentRetryableFailure({ status: "ocr_pending" }), false);
  assert.equal(isDocumentRetryableFailure({ status: "ocr_ready" }), false);
});

test("documentStatusLabel renders failed documents as OCR failures", () => {
  assert.equal(documentStatusLabel("failed"), "OCR failed");
});

test("isDocumentProcessing identifies OCR and indexing work", () => {
  assert.equal(isDocumentProcessing({ status: "ocr_pending" }), true);
  assert.equal(isDocumentProcessing({ status: "statements_pending" }), true);
  assert.equal(isDocumentProcessing({ status: "indexing_pending" }), true);
  assert.equal(isDocumentProcessing({ status: "chunks_pending" }), true);
  assert.equal(isDocumentProcessing({ status: "ocr_ready" }), false);
  assert.equal(isDocumentProcessing({ status: "statements_ready" }), false);
  assert.equal(isDocumentProcessing({ status: "indexed" }), false);
  assert.equal(isDocumentProcessing({ status: "failed" }), false);
  assert.equal(isDocumentProcessing({ status: "statement_failed" }), false);
  assert.equal(isDocumentProcessing({ status: "indexing_failed" }), false);
});

test("documentStatusLabel renders document statuses for readers", () => {
  assert.equal(documentStatusLabel("ocr_pending"), "OCR pending");
  assert.equal(documentStatusLabel("ocr_ready"), "OCR complete");
  assert.equal(documentStatusLabel("statements_pending"), "Extracting statements");
  assert.equal(documentStatusLabel("statements_ready"), "Statements ready");
  assert.equal(documentStatusLabel("indexing_pending"), "Indexing");
  assert.equal(documentStatusLabel("chunks_pending"), "Indexing");
  assert.equal(documentStatusLabel("indexed"), "Ready");
  assert.equal(
    documentStatusLabel("statement_failed"),
    "Statement extraction failed",
  );
  assert.equal(documentStatusLabel("indexing_failed"), "Indexing failed");
  assert.equal(documentStatusLabel("uploaded"), "uploaded");
});
