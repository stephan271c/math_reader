import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act } from "@testing-library/react";
import { toast, type ToastT } from "sonner";

import {
  createDeferred,
  documentFixture,
  waitFor,
} from "@/sections/pdf-viewer/test-utils";
import {
  createDocumentManager,
  fileBackedBy,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

test("PDF adapter opens a local buffer and syncs public viewer state", async () => {
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const openCalls: Array<{
    autoActivate?: boolean;
    buffer: ArrayBuffer;
    documentId?: string;
    name: string;
  }> = [];
  let activeDocumentId: string | null = "backend-doc";
  let order: string[] = ["backend-doc"];
  const docManager = createDocumentManager({
    getActiveDocumentId: () => activeDocumentId,
    getDocumentOrder: () => order,
    getOpenDocuments: () =>
      order.map((documentId) => ({
        id: documentId,
        name: documentId === "viewer-temp" ? "Local.pdf" : "Backend.pdf",
        status: "loaded",
        error: null,
      })),
    isDocumentOpen: (documentId) => order.includes(documentId),
    openDocumentBuffer: (openOptions) => {
      openCalls.push(openOptions);
      return {
        toPromise: async () => {
          const documentId = openOptions.documentId ?? "generated-id";
          order = [...order.filter((id) => id !== documentId), documentId];
          if (openOptions.autoActivate) {
            activeDocumentId = documentId;
          }
        },
      };
    },
  });
  const harness = renderLiveAdapterHarness({ docManager });

  const openResult = await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(buffer),
      fileName: "Local.pdf",
      tempId: "viewer-temp",
    }),
  );

  assert.equal(openResult, "viewer-temp");
  assert.deepEqual(openCalls, [
    {
      autoActivate: true,
      buffer,
      documentId: "viewer-temp",
      name: "Local.pdf",
    },
  ]);
  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      "backend-doc",
      "viewer-temp",
    ]);
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "viewer-temp",
    );
    assert.equal(
      harness.adapter.snapshot.viewerState.documents["viewer-temp"].status,
      "loaded",
    );
  });
});

test("PDF adapter throws fetch failures before viewer open is attempted", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () => {
    throw new Error("PDF unavailable");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  const harness = renderLiveAdapterHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
  });

  await assert.rejects(
    () =>
      runAfterViewerReady(harness, () =>
        harness.adapter.actions.openBackendDocument(
          documentFixture("backend-doc"),
        ),
      ),
    { message: "PDF unavailable" },
  );

  assert.equal(openBufferCalls, 0);
  assert.equal(consoleError.mock.callCount(), 1);
});

test("PDF adapter throws viewer open failures after successful PDF fetch", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  const harness = renderLiveAdapterHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return {
          toPromise: async () => {
            throw new Error("Viewer rejected PDF");
          },
        };
      },
    }),
  });

  await assert.rejects(
    () =>
      runAfterViewerReady(harness, () =>
        harness.adapter.actions.openBackendDocument(
          documentFixture("backend-doc"),
        ),
      ),
    { message: "Viewer rejected PDF" },
  );

  assert.equal(fetchCalls, 1);
  assert.equal(openBufferCalls, 1);
  assert.equal(consoleError.mock.callCount(), 1);
});

test("PDF adapter resolves successful backend opens when post-open sync throws", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  let syncShouldThrow = false;
  const harness = renderLiveAdapterHarness({
    docManager: createDocumentManager({
      getOpenDocuments: () => {
        if (!syncShouldThrow) {
          return [];
        }
        throw new Error("Manager sync failed");
      },
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return {
          toPromise: async () => {
            syncShouldThrow = true;
          },
        };
      },
    }),
  });

  await assert.doesNotReject(() =>
    runAfterViewerReady(harness, () =>
      harness.adapter.actions.openBackendDocument(
        documentFixture("backend-doc"),
      ),
    ),
  );

  assert.equal(openBufferCalls, 1);
  assert.equal(consoleError.mock.callCount(), 1);
});

test("PDF adapter abandons a reset backend open without visible errors and keeps later opens usable", async (t) => {
  const originalFetch = globalThis.fetch;
  const toastCount = toast.getToasts().length;
  const pdfResponses: Array<ReturnType<typeof createDeferred<Response>>> = [];
  globalThis.fetch = async () => {
    const response = createDeferred<Response>();
    pdfResponses.push(response);
    return response.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  let opened = false;
  const harness = renderLiveAdapterHarness({
    docManager: createDocumentManager({
      isDocumentOpen: (documentId) => opened && documentId === "backend-doc",
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return {
          toPromise: async () => {
            opened = true;
          },
        };
      },
    }),
  });

  let cancelledOpen!: Promise<void>;
  act(() => {
    cancelledOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await waitFor(() => assert.equal(pdfResponses.length, 1));
  });
  harness.rerender({ projectId: "project-2" });

  let currentOpen!: Promise<void>;
  act(() => {
    currentOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await waitFor(() => assert.equal(pdfResponses.length, 2));
  });

  await act(async () => {
    pdfResponses[0].resolve(
      new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
    );
    await cancelledOpen;
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, []);

  await act(async () => {
    pdfResponses[1].resolve(
      new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
    );
    await currentOpen;
  });

  assert.equal(openBufferCalls, 1);
  assert.equal(toast.getToasts().length, toastCount);
});

test("PDF adapter openDocument keeps UI-safe fetch failure behavior", async (t) => {
  const originalFetch = globalThis.fetch;
  t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  globalThis.fetch = async () => {
    throw new Error("PDF unavailable");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const harness = renderLiveAdapterHarness({
    docManager: createDocumentManager(),
  });

  await assert.doesNotReject(() =>
    runAfterViewerReady(harness, () =>
      harness.adapter.actions.openDocument(documentFixture("backend-doc")),
    ),
  );

  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("PDF adapter openDocument remains UI-safe when sync throws for an already-open document", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  let syncShouldThrow = false;
  const docManager = createDocumentManager({
    getOpenDocuments: () => {
      if (!syncShouldThrow) {
        return [];
      }
      throw new Error("Manager sync failed");
    },
    isDocumentOpen: () => true,
  });
  const harness = renderLiveAdapterHarness({ docManager });

  let pending!: Promise<void>;
  act(() => {
    pending = harness.adapter.actions.openDocument(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    syncShouldThrow = true;
    await pending;
  });
  assert.equal(consoleError.mock.callCount(), 1);
});
