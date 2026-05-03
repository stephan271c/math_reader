import test from "node:test";
import assert from "node:assert/strict";

import {
  documentStatusLabel,
  isDocumentProcessing,
  isDocumentOcrFailed,
} from "./document-status";

test("isDocumentOcrFailed identifies failed OCR documents", () => {
  assert.equal(isDocumentOcrFailed({ status: "failed" }), true);
  assert.equal(isDocumentOcrFailed({ status: "ocr_pending" }), false);
  assert.equal(isDocumentOcrFailed({ status: "ocr_ready" }), false);
});

test("documentStatusLabel renders failed documents as OCR failures", () => {
  assert.equal(documentStatusLabel("failed"), "OCR failed");
});

test("isDocumentProcessing identifies OCR and indexing work", () => {
  assert.equal(isDocumentProcessing({ status: "ocr_pending" }), true);
  assert.equal(isDocumentProcessing({ status: "chunks_pending" }), true);
  assert.equal(isDocumentProcessing({ status: "ocr_ready" }), false);
  assert.equal(isDocumentProcessing({ status: "indexed" }), false);
  assert.equal(isDocumentProcessing({ status: "failed" }), false);
});

test("documentStatusLabel renders document statuses for readers", () => {
  assert.equal(documentStatusLabel("ocr_pending"), "OCR pending");
  assert.equal(documentStatusLabel("ocr_ready"), "OCR complete");
  assert.equal(documentStatusLabel("chunks_pending"), "Indexing");
  assert.equal(documentStatusLabel("indexed"), "Ready");
  assert.equal(documentStatusLabel("uploaded"), "uploaded");
});
