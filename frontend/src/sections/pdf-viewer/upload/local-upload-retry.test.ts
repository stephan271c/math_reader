import assert from "node:assert/strict";
import { Blob as NodeBlob, File as NodeFile } from "node:buffer";
import { test } from "node:test";
import { act, waitFor } from "@testing-library/react";
import { toast, type ToastT } from "sonner";

import {
  captureFetchRequest,
  jsonResponse,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { renderRetryUploadHarness } from "@/sections/pdf-viewer/upload/local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";

const RETRY_UPLOAD_FAILURE_MESSAGE =
  'Backend request failed: {"error":{"message":"Backend upload rejected the PDF."}}';

function assertSyncedRetryUpload(
  harness: ReturnType<typeof renderRetryUploadHarness>,
): void {
  assert.deepEqual(harness.getLocalUploadListState()["viewer-temp"], {
    status: "synced",
  });
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

test("retry upload uses the draft project when the active project is unavailable", async (t) => {
  const originalFetch = globalThis.fetch;
  const originalBlob = globalThis.Blob;
  const originalFile = globalThis.File;
  globalThis.Blob = NodeBlob as typeof Blob;
  globalThis.File = NodeFile as typeof File;
  const uploadRequests: RecordedFetchRequest[] = [];
  globalThis.fetch = async (input, init) => {
    uploadRequests.push(await captureFetchRequest(input, init));
    return jsonResponse(documentFixture("backend-new"));
  };
  t.after(() => {
    globalThis.Blob = originalBlob;
    globalThis.File = originalFile;
    globalThis.fetch = originalFetch;
  });

  const file = new NodeFile(["pdf"], "Local.pdf", {
    type: "application/pdf",
  }) as unknown as File;
  const toastCount = toast.getToasts().length;
  const harness = renderRetryUploadHarness({
    draftFile: file,
    draftProjectId: "project-draft",
  });
  harness.seedProjectDocuments("project-draft");

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assertSyncedRetryUpload(harness));

  assert.equal(uploadRequests.length, 1);
  const request = uploadRequests[0];
  assert.ok(request);
  assert.equal(request.method, "POST");
  assert.equal(
    new URL(request.url).pathname,
    "/api/v1/projects/project-draft/documents/upload",
  );
  assert.match(request.contentType, /^multipart\/form-data;/);
  const multipart = request.formData;
  assert.ok(multipart);
  const uploadedFile = multipart.get("file");
  assert.ok(uploadedFile && typeof uploadedFile !== "string");
  assert.equal((uploadedFile as File).name, file.name);
  assert.equal(uploadedFile.type, file.type);
  assert.equal(await uploadedFile.text(), "pdf");
  assert.deepEqual(harness.projectDocumentIds("project-draft"), [
    "backend-new",
  ]);
  assert.equal(harness.projectDocumentsInvalidated("project-draft"), true);
  assert.equal(harness.projectDocumentsInvalidated(), false);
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
  const harness = renderRetryUploadHarness({
    draftFile: null,
  });

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });

  assert.equal(fetchCalls, 0);
  assert.deepEqual(harness.getLocalUploadListState(), {});
  assert.deepEqual(harness.getPreviewState().previewIds, []);
  assert.equal(harness.projectDocumentsInvalidated(), false);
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
  });

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assert.equal(uploadResponses.length, 1));
  await waitFor(() =>
    assert.deepEqual(harness.getLocalUploadListState()["viewer-temp"], {
      status: "uploading",
    }),
  );

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  assert.equal(uploadResponses.length, 1);

  await act(async () => {
    uploadResponses[0].resolve(jsonResponse(documentFixture("backend-new")));
  });
  await waitFor(() => assertSyncedRetryUpload(harness));

  assert.equal(harness.projectDocumentsInvalidated(), true);
});

test("same-turn retry clicks start only one canonical pending upload", async (t) => {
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
  const harness = renderRetryUploadHarness({ draftFile: file });

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assert.equal(uploadResponses.length, 1));
  await waitFor(() =>
    assert.deepEqual(harness.getLocalUploadListState()["viewer-temp"], {
      status: "uploading",
    }),
  );

  await act(async () => {
    uploadResponses[0].resolve(jsonResponse(documentFixture("backend-new")));
  });
  await waitFor(() => assertSyncedRetryUpload(harness));
});

test("a stale retry response cannot overwrite replaced request ownership", async (t) => {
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
  });
  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assert.equal(uploadResponses.length, 1));
  const staleRequestId = harness.getUploadRequestId();
  assert.ok(staleRequestId);

  harness.replaceDraftRequestOwnership("newer-request");
  assert.notEqual(harness.getUploadRequestId(), staleRequestId);
  assert.equal(harness.getUploadRequestId(), "newer-request");
  assert.equal(harness.getBackendDocumentId(), undefined);

  await act(async () => {
    uploadResponses[0].resolve(jsonResponse(documentFixture("backend-older")));
  });
  await waitFor(() =>
    assert.deepEqual(harness.projectDocumentIds(), ["backend-older"]),
  );
  assert.equal(harness.getBackendDocumentId(), undefined);
});

test("local upload retry failure leaves the draft retryable", async (t) => {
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
  });

  await act(async () => {
    harness.controls.retryUpload("viewer-temp");
  });
  await waitFor(() => assert.equal(toast.getToasts().length, toastCount + 1));

  assert.equal(
    harness.getRetainedRetryFile("viewer-temp"),
    file,
    "Retry intentionally retains the browser File outside Query cache.",
  );
  assert.deepEqual(harness.getLocalUploadListState()["viewer-temp"], {
    status: "error",
  });
  assert.equal(harness.projectDocumentsInvalidated(), false);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Upload failed");
  assert.equal(lastToast().description, RETRY_UPLOAD_FAILURE_MESSAGE);
});
