import assert from "node:assert/strict";
import { test } from "node:test";
import { act } from "@testing-library/react";
import { toast, type ToastT } from "sonner";

import { backendDocumentIdForViewerId } from "@/lib/pdf-viewer-state";
import { jsonResponse } from "@/lib/test-fetch";
import { localUploadBackendDocumentIdsByTempId } from "@/sections/pdf-viewer/upload/use-local-upload-drafts";
import {
  renderRetryUploadHarness,
  retryableLocalUploadState,
} from "./pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";

const RETRY_UPLOAD_FAILURE_MESSAGE =
  'Upload failed: {"error":{"message":"Backend upload rejected the PDF."}}';

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

test("retry upload uses the draft project when the active project is unavailable", async (t) => {
  const originalFetch = globalThis.fetch;
  const uploadPaths: string[] = [];
  globalThis.fetch = async (input) => {
    const url =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.href
          : input.url;
    uploadPaths.push(new URL(url).pathname);
    return jsonResponse(documentFixture("backend-new"));
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const toastCount = toast.getToasts().length;
  const harness = renderRetryUploadHarness({
    draftFile: file,
    draftProjectId: "project-draft",
    initialViewerState: retryableLocalUploadState(),
  });
  harness.seedProjectDocuments("project-draft");

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assert.equal(uploadPaths.length, 1));

  const document = harness.getViewerState().documents["viewer-temp"];
  assert.equal(document.status, "loaded");
  assert.deepEqual(uploadPaths, [
    "/api/v1/projects/project-draft/documents/upload",
  ]);
  assert.equal(harness.projectDocumentsInvalidated("project-draft"), true);
  assert.deepEqual(harness.selectedDocumentIds, [["backend-new"]]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Upload complete");
});

test("retry upload requires an available draft file", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("fetch should not run");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const toastCount = toast.getToasts().length;
  const initialViewerState = retryableLocalUploadState();
  const harness = renderRetryUploadHarness({
    draftFile: null,
    initialViewerState,
  });

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(fetchCalls, 0);
  assert.deepEqual(harness.getViewerState(), initialViewerState);
  assert.equal(harness.projectDocumentsInvalidated(), false);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("local upload retry ignores later clicks while an upload is active", async (t) => {
  const originalFetch = globalThis.fetch;
  const uploadResponses: ReturnType<typeof createDeferred<Response>>[] = [];
  globalThis.fetch = async () => {
    const response = createDeferred<Response>();
    uploadResponses.push(response);
    return response.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderRetryUploadHarness({
    draftFile: file,
    initialViewerState: retryableLocalUploadState(),
  });

  const renderCountBeforeRetry = harness.getRenderCount();
  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assert.equal(uploadResponses.length, 1));
  await waitFor(() =>
    assert.ok(harness.getRenderCount() > renderCountBeforeRetry),
  );

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(uploadResponses.length, 1);

  await act(async () => {
    uploadResponses[0].resolve(jsonResponse(documentFixture("backend-new")));
  });
  await waitFor(() =>
    assert.equal(
      backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp", {
        localUploadBackendDocumentIds: localUploadBackendDocumentIdsByTempId(
          harness.getLocalUploadDrafts(),
        ),
      }),
      "backend-new",
    ),
  );

  assert.equal(
    backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp", {
      localUploadBackendDocumentIds: localUploadBackendDocumentIdsByTempId(
        harness.getLocalUploadDrafts(),
      ),
    }),
    "backend-new",
  );
  assert.equal(harness.projectDocumentsInvalidated(), true);
  assert.deepEqual(harness.selectedDocumentIds, [["backend-new"]]);
});

test("local upload retry failure leaves the document retryable", async (t) => {
  const originalConsoleError = console.error;
  const originalFetch = globalThis.fetch;
  console.error = () => {};
  globalThis.fetch = async () =>
    new Response(
      JSON.stringify({
        error: { message: "Backend upload rejected the PDF." },
      }),
      { status: 500, headers: { "content-type": "application/json" } },
    );
  t.after(() => {
    console.error = originalConsoleError;
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const toastCount = toast.getToasts().length;
  const harness = renderRetryUploadHarness({
    draftFile: file,
    initialViewerState: retryableLocalUploadState(),
  });

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assert.equal(toast.getToasts().length, toastCount + 1));

  const draft = harness.getLocalUploadDrafts()["viewer-temp"];
  assert.equal(draft?.file, file);
  assert.equal(harness.projectDocumentsInvalidated(), false);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Upload failed");
  assert.equal(lastToast().description, RETRY_UPLOAD_FAILURE_MESSAGE);
});
