import test from "node:test";
import assert from "node:assert/strict";

import {
  documentStatusLabel,
  isDocumentOcrFailed,
} from "./document-status";

test("isDocumentOcrFailed identifies failed OCR documents", () => {
  assert.equal(isDocumentOcrFailed({ status: "failed" }), true);
  assert.equal(isDocumentOcrFailed({ status: "ocr_pending" }), false);
  assert.equal(isDocumentOcrFailed({ status: "ocr_ready" }), false);
});

test("documentStatusLabel renders failed documents as OCR failures", () => {
  assert.equal(documentStatusLabel("failed"), "OCR failed");
  assert.equal(documentStatusLabel("ocr_pending"), "ocr_pending");
});
