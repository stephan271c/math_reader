import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act } from "@testing-library/react";
import { toast } from "sonner";

import type { WithTransientHighlightsSuspended } from "@/sections/pdf-viewer/highlights/use-transient-highlights";
import {
  createAutosaveHarness,
  createDeferred,
  installAnnotationSaveErrorLogger,
  installAnnotationSaveFetch,
  installWindowTimers,
  lastToast,
  waitFor,
} from "./autosave-test-utils";

async function flushPendingAutosaveTimer(
  timers: ReturnType<typeof installWindowTimers>,
): Promise<void> {
  await waitFor(() => assert.equal(timers.hasAutosaveTimer(), true));
  assert.equal(timers.flushNextAutosaveTimer(), true);
}

function annotatedPdfUploadResponse(callCount: number): Response {
  return new Response(
    JSON.stringify({
      annotation_revision: callCount,
      document_id: "backend-doc-1",
      has_annotated_pdf: true,
    }),
    { headers: { "content-type": "application/json" }, status: 200 },
  );
}

function createTransientHighlightVisibilityProbe(): {
  highlightsVisible: (viewerDocumentId?: string) => boolean;
  restoredDocumentIds: () => string[];
  suspendedDocumentIds: () => string[];
  wasHiddenDuringRun: (viewerDocumentId?: string) => boolean;
  wasRestoredAfterCurrentSave: (viewerDocumentId?: string) => boolean;
  withTransientHighlightsSuspended: WithTransientHighlightsSuspended;
} {
  const visibilityByDocument = new Map<
    string,
    {
      hiddenDuringRun: boolean;
      restoredAfterCurrentSave: boolean;
      visible: boolean;
    }
  >();
  const restoredDocumentIds: string[] = [];
  const suspendedDocumentIds: string[] = [];
  const stateFor = (viewerDocumentId: string) => {
    const existing = visibilityByDocument.get(viewerDocumentId);
    if (existing) return existing;
    const initialState = {
      hiddenDuringRun: false,
      restoredAfterCurrentSave: false,
      visible: true,
    };
    visibilityByDocument.set(viewerDocumentId, initialState);
    return initialState;
  };
  const withTransientHighlightsSuspended: WithTransientHighlightsSuspended =
    async ({ isCurrent, run, viewerDocumentId }) => {
      const state = stateFor(viewerDocumentId);
      suspendedDocumentIds.push(viewerDocumentId);
      state.visible = false;
      try {
        state.hiddenDuringRun = state.hiddenDuringRun || !state.visible;
        return await run();
      } finally {
        if (isCurrent()) {
          state.visible = true;
          state.restoredAfterCurrentSave = true;
          restoredDocumentIds.push(viewerDocumentId);
        }
      }
    };

  return {
    highlightsVisible: (viewerDocumentId = "doc-1") =>
      stateFor(viewerDocumentId).visible,
    restoredDocumentIds: () => [...restoredDocumentIds],
    suspendedDocumentIds: () => [...suspendedDocumentIds],
    wasHiddenDuringRun: (viewerDocumentId = "doc-1") =>
      stateFor(viewerDocumentId).hiddenDuringRun,
    wasRestoredAfterCurrentSave: (viewerDocumentId = "doc-1") =>
      stateFor(viewerDocumentId).restoredAfterCurrentSave,
    withTransientHighlightsSuspended,
  };
}

test("annotation autosave successful save commits, exports, and uploads the viewer document", async (t) => {
  const timers = installWindowTimers(t);
  const transientHighlightOwner = createTransientHighlightVisibilityProbe();
  const calls = installAnnotationSaveFetch(t, (callCount) => {
    assert.equal(transientHighlightOwner.highlightsVisible("doc-1"), false);
    return annotatedPdfUploadResponse(callCount);
  });
  const committedDocumentIds: string[] = [];
  const exportedDocumentIds: string[] = [];
  const { emitDirtyAnnotationEvent } = createAutosaveHarness({
    annotation: {
      forDocument: (documentId) => {
        return {
          commit: () => ({
            toPromise: async () => {
              assert.equal(
                transientHighlightOwner.highlightsVisible(documentId),
                false,
              );
              committedDocumentIds.push(documentId);
            },
          }),
          createAnnotation: () => ({}),
        };
      },
    },
    exportApi: {
      forDocument: (documentId) => {
        return {
          saveAsCopy: () => ({
            toPromise: async () => {
              assert.equal(
                transientHighlightOwner.highlightsVisible(documentId),
                false,
              );
              exportedDocumentIds.push(documentId);
              return new ArrayBuffer(4);
            },
          }),
        };
      },
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
    },
    withTransientHighlightsSuspended:
      transientHighlightOwner.withTransientHighlightsSuspended,
  });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);

  await waitFor(() => {
    assert.deepEqual(committedDocumentIds, ["doc-1"]);
    assert.deepEqual(exportedDocumentIds, ["doc-1"]);
    assert.equal(calls.length, 1);
  });
  assert.deepEqual(transientHighlightOwner.suspendedDocumentIds(), ["doc-1"]);
  assert.equal(transientHighlightOwner.wasHiddenDuringRun("doc-1"), true);
  assert.equal(transientHighlightOwner.highlightsVisible(), true);
  assert.equal(
    transientHighlightOwner.wasRestoredAfterCurrentSave("doc-1"),
    true,
  );
  assert.equal(
    calls[0].url,
    "http://api.test/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  const savedFile = calls[0].formData?.get("file");
  assert.ok(savedFile);
});

test("annotation autosave replays a change captured during an active save", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { emitDirtyAnnotationEvent } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
  });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await Promise.resolve();

  emitDirtyAnnotationEvent();

  await act(async () => {
    commit.resolve();
    await Promise.resolve();
  });
  await waitFor(() => {
    assert.equal(calls.length, 1);
  });
  await act(async () => {
    await flushPendingAutosaveTimer(timers);
    await Promise.resolve();
  });
  await waitFor(() => assert.equal(calls.length, 2));
});

test("annotation autosave retries a failed save once when a new edit arrives in flight", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(
    t,
    () => new Response("Save failed", { status: 500 }),
  );
  const commit = createDeferred();
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const { emitDirtyAnnotationEvent } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
  });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await Promise.resolve();

  emitDirtyAnnotationEvent();
  commit.resolve();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(autosaveErrors.callCount(), 1);
  });

  await flushPendingAutosaveTimer(timers);
  await waitFor(() => {
    assert.equal(calls.length, 2);
    assert.equal(autosaveErrors.callCount(), 2);
  });
});

test("annotation autosave waits for a local upload to gain a backend id", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const { emitDirtyAnnotationEvent, setUploadStatus } = createAutosaveHarness({
    uploadState: "uploading",
  });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);

  await Promise.resolve();
  assert.equal(calls.length, 0);

  await act(async () => {
    setUploadStatus("synced");
    await Promise.resolve();
  });
  await flushPendingAutosaveTimer(timers);

  await waitFor(() => assert.equal(calls.length, 1));
});

test("annotation autosave failed save is visible and a later change can recover", async (t) => {
  const timers = installWindowTimers(t);
  let fail = true;
  const calls = installAnnotationSaveFetch(t, (callCount) => {
    if (fail) {
      return new Response("Save failed", { status: 500 });
    }
    return new Response(
      JSON.stringify({
        annotation_revision: callCount,
        document_id: "backend-doc-1",
        has_annotated_pdf: true,
      }),
      { headers: { "content-type": "application/json" }, status: 200 },
    );
  });
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const { emitDirtyAnnotationEvent } = createAutosaveHarness();

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(autosaveErrors.callCount(), 1);
  });
  assert.equal(lastToast()?.title, "Annotation save failed");

  fail = false;
  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await waitFor(() => assert.equal(calls.length, 2));
});

test("late autosave completion after upload failure is stale and does not toast or restore highlights", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const toastCount = toast.getToasts().length;
  const transientHighlightOwner = createTransientHighlightVisibilityProbe();
  const committedDocumentIds: string[] = [];
  const { emitDirtyAnnotationEvent, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: (documentId) => ({
        commit: () => ({
          toPromise: () => {
            committedDocumentIds.push(documentId);
            return commit.promise;
          },
        }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    withTransientHighlightsSuspended:
      transientHighlightOwner.withTransientHighlightsSuspended,
  });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await waitFor(() =>
    assert.equal(transientHighlightOwner.highlightsVisible(), false),
  );

  await act(async () => {
    setUploadStatus("error");
    await Promise.resolve();
  });
  commit.resolve();

  await Promise.resolve();
  assert.equal(calls.length, 0);
  assert.deepEqual(committedDocumentIds, ["doc-1"]);
  assert.deepEqual(transientHighlightOwner.suspendedDocumentIds(), ["doc-1"]);
  assert.equal(transientHighlightOwner.wasHiddenDuringRun("doc-1"), true);
  assert.equal(transientHighlightOwner.highlightsVisible(), false);
  assert.equal(
    transientHighlightOwner.wasRestoredAfterCurrentSave("doc-1"),
    false,
  );
  assert.deepEqual(transientHighlightOwner.restoredDocumentIds(), []);
  assert.equal(autosaveErrors.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave retries the current backend document after backend remap", async (t) => {
  const timers = installWindowTimers(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const toastCount = toast.getToasts().length;
  const staleUpload = createDeferred<Response>();
  const originalFetch = globalThis.fetch;
  const transientHighlightOwner = createTransientHighlightVisibilityProbe();
  const exportedDocumentIds: string[] = [];
  const uploadUrls: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    uploadUrls.push(request.url);
    await Promise.resolve();
    if (uploadUrls.length === 1) {
      return staleUpload.promise;
    }
    return new Response(
      JSON.stringify({
        annotation_revision: uploadUrls.length,
        document_id: "backend-doc-2",
        has_annotated_pdf: true,
      }),
      { headers: { "content-type": "application/json" }, status: 200 },
    );
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { emitDirtyAnnotationEvent, replaceCurrentDocument } =
    createAutosaveHarness({
      exportApi: {
        forDocument: (documentId) => ({
          saveAsCopy: () => ({
            toPromise: async () => {
              exportedDocumentIds.push(documentId);
              return new ArrayBuffer(4);
            },
          }),
        }),
        saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
      },
      withTransientHighlightsSuspended:
        transientHighlightOwner.withTransientHighlightsSuspended,
    });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await waitFor(() => assert.equal(uploadUrls.length, 1));
  assert.equal(transientHighlightOwner.highlightsVisible(), false);

  await act(async () => {
    replaceCurrentDocument("backend-doc-2");
    emitDirtyAnnotationEvent();
  });

  await act(async () => {
    staleUpload.resolve(
      new Response(
        JSON.stringify({
          annotation_revision: 1,
          document_id: "backend-doc-1",
          has_annotated_pdf: true,
        }),
        { headers: { "content-type": "application/json" }, status: 200 },
      ),
    );
    await Promise.resolve();
  });
  assert.equal(transientHighlightOwner.highlightsVisible(), false);

  await act(async () => {
    await flushPendingAutosaveTimer(timers);
    await waitFor(() => assert.equal(uploadUrls.length, 2));
  });

  assert.equal(
    uploadUrls[0],
    "http://api.test/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  assert.equal(
    uploadUrls[1],
    "http://api.test/api/v1/documents/backend-doc-2/pdf/annotated",
  );
  await waitFor(() =>
    assert.equal(transientHighlightOwner.highlightsVisible(), true),
  );
  assert.deepEqual(exportedDocumentIds, ["doc-1", "doc-1"]);
  assert.equal(autosaveErrors.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave retries the current API URL after API URL change", async (t) => {
  const timers = installWindowTimers(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const toastCount = toast.getToasts().length;
  const staleUpload = createDeferred<Response>();
  const originalFetch = globalThis.fetch;
  const transientHighlightOwner = createTransientHighlightVisibilityProbe();
  const exportedDocumentIds: string[] = [];
  const uploadUrls: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    uploadUrls.push(request.url);
    await Promise.resolve();
    if (uploadUrls.length === 1) {
      return staleUpload.promise;
    }
    return new Response(
      JSON.stringify({
        annotation_revision: uploadUrls.length,
        document_id: "backend-doc-1",
        has_annotated_pdf: true,
      }),
      { headers: { "content-type": "application/json" }, status: 200 },
    );
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { emitDirtyAnnotationEvent, setApiUrl } = createAutosaveHarness({
    exportApi: {
      forDocument: (documentId) => ({
        saveAsCopy: () => ({
          toPromise: async () => {
            exportedDocumentIds.push(documentId);
            return new ArrayBuffer(4);
          },
        }),
      }),
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
    },
    withTransientHighlightsSuspended:
      transientHighlightOwner.withTransientHighlightsSuspended,
  });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await waitFor(() => assert.equal(uploadUrls.length, 1));
  assert.equal(transientHighlightOwner.highlightsVisible(), false);

  await act(async () => {
    setApiUrl("http://api.next");
    emitDirtyAnnotationEvent();
  });

  await act(async () => {
    staleUpload.reject(new Error("Stale upload failed"));
    await Promise.resolve();
  });
  assert.equal(transientHighlightOwner.highlightsVisible(), false);

  await flushPendingAutosaveTimer(timers);

  await waitFor(() => {
    assert.equal(uploadUrls.length, 2);
  });
  assert.equal(
    uploadUrls[0],
    "http://api.test/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  assert.equal(
    uploadUrls[1],
    "http://api.next/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  await waitFor(() =>
    assert.equal(transientHighlightOwner.highlightsVisible(), true),
  );
  assert.deepEqual(exportedDocumentIds, ["doc-1", "doc-1"]);
  assert.equal(autosaveErrors.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("closing a viewer document suppresses stale autosave completion side effects", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const toastCount = toast.getToasts().length;
  const transientHighlightOwner = createTransientHighlightVisibilityProbe();
  const committedDocumentIds: string[] = [];
  const { closeViewerDocument, emitDirtyAnnotationEvent } =
    createAutosaveHarness({
      annotation: {
        forDocument: (documentId) => ({
          commit: () => ({
            toPromise: () => {
              committedDocumentIds.push(documentId);
              return commit.promise;
            },
          }),
          createAnnotation: () => ({}),
        }),
      },
      exportApi: {
        saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
      },
      withTransientHighlightsSuspended:
        transientHighlightOwner.withTransientHighlightsSuspended,
    });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await waitFor(() =>
    assert.equal(transientHighlightOwner.highlightsVisible(), false),
  );

  await act(async () => {
    closeViewerDocument("doc-1");
    await Promise.resolve();
  });
  commit.resolve();

  await Promise.resolve();
  assert.equal(calls.length, 0);
  assert.deepEqual(committedDocumentIds, ["doc-1"]);
  assert.deepEqual(transientHighlightOwner.suspendedDocumentIds(), ["doc-1"]);
  assert.equal(transientHighlightOwner.wasHiddenDuringRun("doc-1"), true);
  assert.equal(transientHighlightOwner.highlightsVisible(), false);
  assert.equal(
    transientHighlightOwner.wasRestoredAfterCurrentSave("doc-1"),
    false,
  );
  assert.deepEqual(transientHighlightOwner.restoredDocumentIds(), []);
  assert.equal(autosaveErrors.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("unmounting autosave aborts uploads without completion side effects", async (t) => {
  const timers = installWindowTimers(t);
  const autosaveErrors = installAnnotationSaveErrorLogger(t);
  const toastCount = toast.getToasts().length;
  const uploadSignals: AbortSignal[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    uploadSignals.push(request.signal);
    return new Promise<Response>((_resolve, reject) => {
      request.signal.addEventListener("abort", () => {
        reject(new DOMException("Aborted", "AbortError"));
      });
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { emitDirtyAnnotationEvent, unmount } = createAutosaveHarness();

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);
  await waitFor(() => assert.equal(uploadSignals.length, 1));

  await act(async () => {
    unmount();
    await Promise.resolve();
  });

  await waitFor(() => assert.equal(uploadSignals[0].aborted, true));
  assert.equal(autosaveErrors.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave restores transient highlights after a current save", async (t) => {
  const timers = installWindowTimers(t);
  const transientHighlightOwner = createTransientHighlightVisibilityProbe();
  const calls = installAnnotationSaveFetch(t, (callCount) => {
    assert.equal(transientHighlightOwner.highlightsVisible("doc-1"), false);
    return annotatedPdfUploadResponse(callCount);
  });
  const exportedDocumentIds: string[] = [];
  const { emitDirtyAnnotationEvent } = createAutosaveHarness({
    exportApi: {
      forDocument: (documentId) => ({
        saveAsCopy: () => ({
          toPromise: async () => {
            assert.equal(
              transientHighlightOwner.highlightsVisible(documentId),
              false,
            );
            exportedDocumentIds.push(documentId);
            return new ArrayBuffer(4);
          },
        }),
      }),
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
    },
    withTransientHighlightsSuspended:
      transientHighlightOwner.withTransientHighlightsSuspended,
  });

  emitDirtyAnnotationEvent();
  assert.equal(timers.flushNextAutosaveTimer(), true);

  await waitFor(() => assert.equal(calls.length, 1));
  assert.deepEqual(transientHighlightOwner.suspendedDocumentIds(), ["doc-1"]);
  assert.equal(transientHighlightOwner.wasHiddenDuringRun("doc-1"), true);
  assert.deepEqual(exportedDocumentIds, ["doc-1"]);
  assert.equal(transientHighlightOwner.highlightsVisible(), true);
  assert.equal(
    transientHighlightOwner.wasRestoredAfterCurrentSave("doc-1"),
    true,
  );
  assert.deepEqual(transientHighlightOwner.restoredDocumentIds(), ["doc-1"]);
});
