import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

import {
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
} from "@/lib/pdf-viewer-state";
import { jsonResponse } from "@/lib/test-fetch";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  renderRetryUploadHarness,
  retryableLocalUploadState,
} from "./pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";

test("local upload completion skips side effects when sync transition is not applied", async (t) => {
  const originalFetch = globalThis.fetch;
  const uploadResponse = createDeferred<Response>();
  let uploadCalls = 0;
  globalThis.fetch = async () => {
    uploadCalls += 1;
    return uploadResponse.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderRetryUploadHarness({
    draftFile: file,
    initialViewerState: retryableLocalUploadState(),
  });

  harness.controls.retryUpload("viewer-temp");
  await waitFor(() => assert.equal(uploadCalls, 1));
  const draftBeforeCompletion = {
    ...useWorkspaceStateStore.getState().localUploadsById["viewer-temp"],
  };

  harness.setViewerState((current) => ({
    ...current,
    documents: {
      ...current.documents,
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Replacement.pdf",
        status: "loaded",
        error: null,
        upload: { status: "synced", backendDocumentId: "backend-replacement" },
      }),
    },
  }));

  const toastCount = toast.getToasts().length;
  uploadResponse.resolve(jsonResponse(documentFixture("backend-new")));
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(
    backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp"),
    "backend-replacement",
  );
  assert.deepEqual(harness.invalidatedProjectDocuments, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.deepEqual(
    useWorkspaceStateStore.getState().localUploadsById["viewer-temp"],
    draftBeforeCompletion,
  );
  assert.equal(toast.getToasts().length, toastCount);
});

test("local upload failure skips draft update when failure transition is not applied", async (t) => {
  const originalFetch = globalThis.fetch;
  const uploadResponse = createDeferred<Response>();
  let uploadCalls = 0;
  globalThis.fetch = async () => {
    uploadCalls += 1;
    return uploadResponse.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderRetryUploadHarness({
    draftFile: file,
    initialViewerState: retryableLocalUploadState(),
  });

  harness.controls.retryUpload("viewer-temp");
  await waitFor(() => assert.equal(uploadCalls, 1));
  const draftBeforeCompletion = {
    ...useWorkspaceStateStore.getState().localUploadsById["viewer-temp"],
  };

  harness.setViewerState((current) => ({
    ...current,
    documents: {
      ...current.documents,
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Replacement.pdf",
        status: "loaded",
        error: null,
        upload: { status: "synced", backendDocumentId: "backend-replacement" },
      }),
    },
  }));

  const toastCount = toast.getToasts().length;
  uploadResponse.resolve(
    new Response(
      JSON.stringify({
        error: { message: "Backend upload rejected the PDF." },
      }),
      { status: 500, headers: { "content-type": "application/json" } },
    ),
  );
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(
    backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp"),
    "backend-replacement",
  );
  assert.deepEqual(harness.invalidatedProjectDocuments, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.deepEqual(
    useWorkspaceStateStore.getState().localUploadsById["viewer-temp"],
    draftBeforeCompletion,
  );
  assert.equal(toast.getToasts().length, toastCount);
});
