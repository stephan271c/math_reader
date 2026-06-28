import assert from "node:assert/strict";
import { test } from "node:test";
import { toast, type ToastT } from "sonner";

import {
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { jsonResponse } from "@/lib/test-fetch";
import {
  renderRetryUploadHarness,
  retryableLocalUploadState,
} from "./pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";

const RETRY_MISSING_PROJECT_MESSAGE =
  "No active project is available. Select a project, then retry upload.";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

test("retry upload reports missing active project without starting upload", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("fetch should not run");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const toastCount = toast.getToasts().length;
  const harness = renderRetryUploadHarness({
    draftFile: file,
    getCurrentProjectId: () => "",
    initialViewerState: retryableLocalUploadState(),
  });

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));

  const document = harness.getViewerState().documents["viewer-temp"];
  assert.equal(fetchCalls, 0);
  assert.equal(document.status, "loaded");
  assert.equal(document.upload.status, "error");
  assert.equal(document.upload.message, RETRY_MISSING_PROJECT_MESSAGE);
  assert.deepEqual(harness.invalidatedProjectDocuments, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Upload retry unavailable");
  assert.equal(toastEntry.description, RETRY_MISSING_PROJECT_MESSAGE);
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

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(fetchCalls, 0);
  assert.deepEqual(harness.getViewerState(), initialViewerState);
  assert.deepEqual(harness.invalidatedProjectDocuments, []);
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("retry upload ignores stale nonretryable viewer documents", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("fetch should not run");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const cases: Array<{
    name: string;
    state: ViewerState;
    viewerDocumentId: string;
  }> = [
    {
      name: "missing document",
      state: {
        activeDocumentId: null,
        openDocumentIds: [],
        documents: {},
      },
      viewerDocumentId: "viewer-temp",
    },
    {
      name: "project-backed document",
      state: {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        documents: {
          "backend-doc": createProjectViewerDocumentSnapshot({
            id: "backend-doc",
            name: "Project.pdf",
            status: "loaded",
            error: null,
          }),
        },
      },
      viewerDocumentId: "backend-doc",
    },
    {
      name: "uploading local document",
      state: {
        activeDocumentId: "viewer-temp",
        openDocumentIds: ["viewer-temp"],
        documents: {
          "viewer-temp": createLocalUploadViewerDocumentSnapshot({
            viewerId: "viewer-temp",
            name: "Local.pdf",
            status: "loaded",
            error: null,
            upload: { status: "uploading" },
          }),
        },
      },
      viewerDocumentId: "viewer-temp",
    },
    {
      name: "synced local document",
      state: {
        activeDocumentId: "viewer-temp",
        openDocumentIds: ["viewer-temp"],
        documents: {
          "viewer-temp": createLocalUploadViewerDocumentSnapshot({
            viewerId: "viewer-temp",
            name: "Local.pdf",
            status: "loaded",
            error: null,
            upload: { status: "synced", backendDocumentId: "backend-doc" },
          }),
        },
      },
      viewerDocumentId: "viewer-temp",
    },
  ];

  for (const testCase of cases) {
    const toastCount = toast.getToasts().length;
    const harness = renderRetryUploadHarness({
      draftFile: file,
      initialViewerState: testCase.state,
    });

    harness.controls.retryUpload(testCase.viewerDocumentId);
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(fetchCalls, 0, testCase.name);
    assert.deepEqual(harness.getViewerState(), testCase.state, testCase.name);
    assert.deepEqual(harness.invalidatedProjectDocuments, [], testCase.name);
    assert.deepEqual(harness.selectedDocumentIds, [], testCase.name);
    assert.equal(toast.getToasts().length, toastCount, testCase.name);
  }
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

  harness.controls.retryUpload("viewer-temp");
  await waitFor(() => assert.equal(uploadResponses.length, 1));
  assert.equal(
    harness.getViewerState().documents["viewer-temp"]?.upload.status,
    "uploading",
  );

  harness.controls.retryUpload("viewer-temp");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(uploadResponses.length, 1);

  uploadResponses[0].resolve(jsonResponse(documentFixture("backend-new")));
  await waitFor(() =>
    assert.equal(
      backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp"),
      "backend-new",
    ),
  );

  assert.equal(
    backendDocumentIdForViewerId(harness.getViewerState(), "viewer-temp"),
    "backend-new",
  );
  assert.deepEqual(harness.selectedDocumentIds, [["backend-new"]]);
});
