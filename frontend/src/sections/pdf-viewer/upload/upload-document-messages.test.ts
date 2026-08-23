import assert from "node:assert/strict";
import { test } from "node:test";

import { uploadFinishedToastForDocument } from "./upload-document-messages";

test("upload finished toast reports explicit status warnings and neutral boundary fallbacks", () => {
  assert.deepEqual(
    uploadFinishedToastForDocument("Ocr.pdf", {
      processing_status: {
        completed: 0,
        failure: "failed",
        phase: "ocr",
        total: null,
      },
    }),
    {
      level: "warning",
      title: "PDF saved, OCR could not be queued",
      description:
        "Ocr.pdf is synced to the project. Retry OCR from the document list.",
    },
  );

  assert.deepEqual(
    uploadFinishedToastForDocument("Statements.pdf", {
      processing_status: {
        completed: 0,
        failure: "failed",
        phase: "statement_extraction",
        total: null,
      },
    }),
    {
      level: "warning",
      title: "PDF saved, statement extraction failed",
      description:
        "Statements.pdf is synced to the project. Resume extraction from the document list.",
    },
  );

  const indexingFailureToast = uploadFinishedToastForDocument("Index.pdf", {
    processing_status: {
      completed: 0,
      failure: "failed",
      phase: "embedding",
      total: null,
    },
  });
  assert.equal(indexingFailureToast.level, "warning");
  assert.equal(indexingFailureToast.title, "PDF saved, indexing failed");
  assert.equal(
    indexingFailureToast.description,
    "Index.pdf is synced to the project, but indexing did not finish.",
  );
  assert.equal(
    indexingFailureToast.description.includes("document list"),
    false,
  );

  assert.deepEqual(
    uploadFinishedToastForDocument("Pending.pdf", {
      processing_status: {
        completed: 0,
        failure: null,
        phase: "ocr",
        total: null,
      },
    }),
    {
      level: "success",
      title: "Upload complete",
      description: "Pending.pdf is now synced to the project.",
    },
  );

  assert.deepEqual(
    uploadFinishedToastForDocument("Ready.pdf", {
      processing_status: {
        completed: 0,
        failure: null,
        phase: "ready",
        total: null,
      },
    }),
    {
      level: "success",
      title: "Upload complete",
      description: "Ready.pdf is now synced to the project.",
    },
  );
});
