import assert from "node:assert/strict";
import { test } from "node:test";

import { PdfAdapterUserVisibleError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import { ensureBackendDocumentOpen } from "./ensure-backend-document-open";

test("ensureBackendDocumentOpen propagates pdf fetch failures", async () => {
  await assert.rejects(
    () =>
      ensureBackendDocumentOpen({
        backendDocumentId: "backend-doc",
        isBackendDocumentOpen: () => false,
        openBackendDocument: async () => {
          throw new PdfAdapterUserVisibleError(
            "Failed to open PDF",
            "PDF unavailable",
          );
        },
        projectDocuments: [documentFixture("backend-doc")],
      }),
    (error) => {
      assert.equal(error instanceof PdfAdapterUserVisibleError, true);
      assert.equal(
        (error as PdfAdapterUserVisibleError).title,
        "Failed to open PDF",
      );
      assert.equal(
        (error as PdfAdapterUserVisibleError).description,
        "PDF unavailable",
      );
      return true;
    },
  );
});

test("ensureBackendDocumentOpen propagates viewer open failures", async () => {
  await assert.rejects(
    () =>
      ensureBackendDocumentOpen({
        backendDocumentId: "backend-doc",
        isBackendDocumentOpen: () => false,
        openBackendDocument: async () => {
          throw new PdfAdapterUserVisibleError(
            "Failed to open PDF",
            "Viewer rejected PDF",
          );
        },
        projectDocuments: [documentFixture("backend-doc")],
      }),
    { message: "Viewer rejected PDF" },
  );
});

test("ensureBackendDocumentOpen opens a closed project document", async () => {
  let openCalls = 0;

  await assert.doesNotReject(() =>
    ensureBackendDocumentOpen({
      backendDocumentId: "backend-doc",
      isBackendDocumentOpen: () => false,
      openBackendDocument: async () => {
        openCalls += 1;
      },
      projectDocuments: [documentFixture("backend-doc")],
    }),
  );

  assert.equal(openCalls, 1);
});
