import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

import {
  createDeferred,
  createSelectionHarness,
  createSelectionReader,
  existingPendingSelection,
  installSelectionResolveFetch,
  jsonResponse,
  resolvedSelectionResponse,
  selectionChange,
  syncedLocalDocument,
  waitFor,
} from "./use-selection-resolution-test-utils";

test("stale selected-text capture does not resolve or mutate after selection loss", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Stale capture should not call the backend");
  });
  const selectedText = createDeferred<string[]>();
  const harness = createSelectionHarness({
    initialPendingSelection: existingPendingSelection,
  });
  harness.seedVisibleHighlights("viewer-doc");

  const staleSync = harness.controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        selectedTextPromise: selectedText.promise,
      }),
    }),
  );
  await harness.controls.syncPendingSelection(
    selectionChange({ hasSelection: false }),
  );

  selectedText.resolve(["Raw PDF text"]);
  await staleSync;

  assert.equal(calls.length, 0);
  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("new selection applies latest result and suppresses stale completion", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const staleBackendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, (callCount) => {
    if (callCount === 1) {
      return staleBackendResponse.promise;
    }
    return jsonResponse(
      resolvedSelectionResponse({
        line_regions: [{ bbox_2d: [5, 6, 7, 8], page_index: 0 }],
        selection_expansion: {
          expanded_offsets: { end: 20, start: 0 },
          expanded_statement_indices: [1],
          original_offsets: { end: 10, start: 0 },
          threshold: 0.5,
        },
        text: "Latest resolved markdown",
      }),
    );
  });
  const { controls, getPendingSelection, getVisibleHighlights } =
    createSelectionHarness();

  const staleSync = controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));

  await controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        textSegments: ["New raw PDF text"],
      }),
    }),
  );

  assert.equal(calls.length, 2);
  assert.equal(getPendingSelection()?.text, "Latest resolved markdown");
  assert.deepEqual(getVisibleHighlights("viewer-doc"), [
    { bbox_2d: [5, 6, 7, 8], page_index: 0 },
  ]);

  staleBackendResponse.resolve(
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
        selection_expansion: {
          expanded_offsets: { end: 20, start: 0 },
          expanded_statement_indices: [1],
          original_offsets: { end: 10, start: 0 },
          threshold: 0.5,
        },
        text: "Stale resolved markdown",
      }),
    ),
  );
  await staleSync;

  assert.equal(getPendingSelection()?.text, "Latest resolved markdown");
  assert.deepEqual(getVisibleHighlights("viewer-doc"), [
    { bbox_2d: [5, 6, 7, 8], page_index: 0 },
  ]);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("stale backend rejection after selection loss is silent", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness();
  harness.seedVisibleHighlights("viewer-doc");

  const staleSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));
  await harness.controls.syncPendingSelection(
    selectionChange({ hasSelection: false }),
  );

  backendResponse.reject(new Error("stale backend failed"));
  await staleSync;

  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
});

test("API URL change suppresses stale backend fallback", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness();
  harness.seedVisibleHighlights("viewer-doc");
  const visibleBeforeUrlChange = harness.getVisibleHighlights("viewer-doc");

  const pendingSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));

  harness.rerender({ apiUrl: "http://next-api.test" });

  backendResponse.reject(new Error("stale API URL failed"));
  await pendingSync;

  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(
    harness.getVisibleHighlights("viewer-doc"),
    visibleBeforeUrlChange,
  );
});

test("closing selected document suppresses stale pending selection and highlights", async (t) => {
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness();

  const pendingSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));

  harness.rerender({ openDocumentIds: [] });

  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);

  backendResponse.resolve(
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
        selection_expansion: {
          expanded_offsets: { end: 20, start: 0 },
          expanded_statement_indices: [1],
          original_offsets: { end: 10, start: 0 },
          threshold: 0.5,
        },
      }),
    ),
  );
  await pendingSync;

  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), []);
});

test("unmount suppresses stale fallback side effects", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness();

  const pendingSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));

  harness.unmount();

  backendResponse.reject(new Error("stale unmounted selection failed"));
  await pendingSync;

  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("selection loss for an unrelated document preserves active backend resolution", async (t) => {
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness({
    localUploadBackendDocumentIds: {
      "other-viewer-doc": "other-backend-doc",
      "viewer-doc": "backend-doc",
    },
    viewerDocuments: {
      "other-viewer-doc": syncedLocalDocument({
        backendDocumentId: "other-backend-doc",
        name: "Other Paper.pdf",
        viewerId: "other-viewer-doc",
      }),
      "viewer-doc": syncedLocalDocument({
        backendDocumentId: "backend-doc",
        name: "Active Paper.pdf",
        viewerId: "viewer-doc",
      }),
    },
  });
  harness.seedVisibleHighlights("viewer-doc", [
    { bbox_2d: [10, 11, 12, 13], page_index: 0 },
  ]);
  harness.seedVisibleHighlights("other-viewer-doc");

  const pendingSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));

  await harness.controls.syncPendingSelection(
    selectionChange({
      documentId: "other-viewer-doc",
      hasSelection: false,
    }),
  );

  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.getVisibleHighlights("other-viewer-doc"), []);
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), [
    { bbox_2d: [10, 11, 12, 13], page_index: 0 },
  ]);

  backendResponse.resolve(
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
        selection_expansion: {
          expanded_offsets: { end: 20, start: 0 },
          expanded_statement_indices: [1],
          original_offsets: { end: 10, start: 0 },
          threshold: 0.5,
        },
      }),
    ),
  );
  await pendingSync;

  assert.deepEqual(harness.getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(harness.getPendingSelection()?.text, "Resolved markdown");
  assert.deepEqual(harness.getVisibleHighlights("viewer-doc"), [
    { bbox_2d: [1, 2, 3, 4], page_index: 0 },
  ]);
  assert.deepEqual(harness.getVisibleHighlights("other-viewer-doc"), []);
});
