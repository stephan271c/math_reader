import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";
import { renderToString } from "react-dom/server";
import { toast, type ToastT } from "sonner";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  DocumentManagerCapability,
  PluginRegistry,
} from "@/providers/pdf-viewer/embedpdf-capabilities";
import {
  createDeferred,
  documentFixture,
  waitFor,
} from "@/providers/pdf-viewer-test-utils";
import {
  useEmbedPdfAdapter,
  useEmbedPdfAdapterRuntime,
  type PdfAdapterRuntime,
} from "./use-embedpdf-adapter";

function createDocumentManager(
  overrides: Partial<DocumentManagerCapability> = {},
): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => [],
    getOpenDocuments: () => [],
    isDocumentOpen: () => false,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
    ...overrides,
  };
}

function plugin(capability: unknown): { provides: () => unknown } {
  return {
    provides: () => capability,
  };
}

function createRegistry(
  plugins: Record<string, { provides?: () => unknown } | null>,
): PluginRegistry {
  return {
    getPlugin: (name) => plugins[name],
  };
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

const noop = () => {};
const noopSyncPendingSelection = async () => {};

function fileBackedBy(buffer: ArrayBuffer): File {
  return {
    arrayBuffer: async () => {
      return buffer;
    },
    name: "Local.pdf",
    type: "application/pdf",
  } as File;
}

function renderAdapterHarness(options: {
  apiUrl?: string;
  docManager: DocumentManagerCapability | null;
  projectId?: string;
}): {
  adapter: ReturnType<typeof useEmbedPdfAdapter>;
  runtime: PdfAdapterRuntime;
} {
  let adapter!: ReturnType<typeof useEmbedPdfAdapter>;
  let runtime!: PdfAdapterRuntime;

  function Harness() {
    runtime = useEmbedPdfAdapterRuntime();
    runtime.docManagerRef.current = options.docManager;
    adapter = useEmbedPdfAdapter(runtime, {
      apiUrl: options.apiUrl ?? "http://api.test",
      projectId: options.projectId ?? "project-1",
      scheduleAnnotationAutosave: noop,
      syncPendingSelection: noopSyncPendingSelection,
    });
    return null;
  }

  renderToString(createElement(Harness));
  return { adapter, runtime };
}

function renderLiveAdapterHarness(options: {
  apiUrl?: string;
  docManager: DocumentManagerCapability;
  projectId?: string;
}): {
  readonly adapter: ReturnType<typeof useEmbedPdfAdapter>;
  markViewerReady: () => void;
  rerender: (next: { apiUrl?: string; projectId?: string }) => void;
  readonly runtime: PdfAdapterRuntime;
} {
  let adapter!: ReturnType<typeof useEmbedPdfAdapter>;
  let runtime!: PdfAdapterRuntime;
  let apiUrl = options.apiUrl ?? "http://api.test";
  let projectId = options.projectId ?? "project-1";

  function Harness(props: { apiUrl: string; projectId: string }) {
    runtime = useEmbedPdfAdapterRuntime();
    adapter = useEmbedPdfAdapter(runtime, {
      apiUrl: props.apiUrl,
      projectId: props.projectId,
      scheduleAnnotationAutosave: noop,
      syncPendingSelection: noopSyncPendingSelection,
    });
    return null;
  }

  const view = render(createElement(Harness, { apiUrl, projectId }));
  const markViewerReady = () => {
    act(() => {
      adapter.onViewerReady(
        createRegistry({
          "document-manager": plugin(options.docManager),
        }),
      );
    });
  };
  markViewerReady();

  return {
    get adapter() {
      return adapter;
    },
    markViewerReady,
    rerender: (next) => {
      apiUrl = next.apiUrl ?? apiUrl;
      projectId = next.projectId ?? projectId;
      act(() => {
        view.rerender(createElement(Harness, { apiUrl, projectId }));
      });
    },
    get runtime() {
      return runtime;
    },
  };
}

test("PDF adapter opens a local buffer and syncs public viewer state", async () => {
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const openCalls: Array<{
    autoActivate?: boolean;
    buffer: ArrayBuffer;
    documentId?: string;
    name: string;
  }> = [];
  let order: string[] = [];
  const docManager = createDocumentManager({
    getActiveDocumentId: () => order[0] ?? null,
    getDocumentOrder: () => order,
    getOpenDocuments: () =>
      order.map((documentId) => ({
        id: documentId,
        name: "Local.pdf",
        status: "loaded",
        error: null,
      })),
    isDocumentOpen: (documentId) => order.includes(documentId),
    openDocumentBuffer: (openOptions) => {
      openCalls.push(openOptions);
      return {
        toPromise: async () => {
          order = [openOptions.documentId ?? "generated-id"];
        },
      };
    },
  });
  const { adapter, runtime } = renderAdapterHarness({ docManager });

  const viewerDocumentId = await adapter.actions.openLocalBuffer({
    file: fileBackedBy(buffer),
    fileName: "Local.pdf",
    openDocumentIds: ["viewer-temp"],
    tempId: "viewer-temp",
  });

  assert.equal(viewerDocumentId, "viewer-temp");
  assert.deepEqual(openCalls, [
    {
      autoActivate: true,
      buffer,
      documentId: "viewer-temp",
      name: "Local.pdf",
    },
  ]);
  assert.equal(runtime.bufferCacheRef.current.get("viewer-temp"), buffer);
  assert.deepEqual(runtime.viewerStateRef.current.openDocumentIds, [
    "viewer-temp",
  ]);
  assert.equal(
    runtime.viewerStateRef.current.documents["viewer-temp"].status,
    "loaded",
  );
});

test("PDF adapter cleans local preview artifacts when reset before viewer open", async () => {
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferRead = createDeferred<ArrayBuffer>();
  const openCalls: unknown[] = [];
  const docManager = createDocumentManager({
    openDocumentBuffer: (openOptions) => {
      openCalls.push(openOptions);
      return { toPromise: async () => undefined };
    },
  });
  const harness = renderLiveAdapterHarness({ docManager });
  const file = {
    arrayBuffer: () => bufferRead.promise,
    name: "Local.pdf",
    type: "application/pdf",
  } as File;
  let openResult!: Promise<string>;

  act(() => {
    openResult = harness.adapter.actions.openLocalBuffer({
      file,
      fileName: "Local.pdf",
      openDocumentIds: ["viewer-temp"],
      tempId: "viewer-temp",
    });
  });

  await waitFor(() =>
    assert.equal(
      harness.runtime.viewerStateRef.current.openDocumentIds.includes(
        "viewer-temp",
      ),
      true,
    ),
  );
  harness.rerender({ projectId: "project-2" });

  await act(async () => {
    bufferRead.resolve(buffer);
    await assert.rejects(openResult, {
      name: "AbortError",
      message: "PDF preview open was interrupted.",
    });
  });

  assert.equal(
    harness.runtime.bufferCacheRef.current.has("viewer-temp"),
    false,
  );
  assert.deepEqual(openCalls, []);
  assertNoViewerDocument(harness.runtime.viewerStateRef.current, "viewer-temp");
});

test("PDF adapter closes manager document when reset after viewer open", async () => {
  const closedDocumentIds: string[] = [];
  let managerOpen = false;
  const managerOpenStarted = createDeferred<void>();
  const managerOpenCanFinish = createDeferred<void>();
  const docManager = createDocumentManager({
    closeDocument: (documentId) => {
      closedDocumentIds.push(documentId);
      managerOpen = false;
      return { toPromise: async () => undefined };
    },
    isDocumentOpen: (documentId) => managerOpen && documentId === "viewer-temp",
    openDocumentBuffer: () => ({
      toPromise: async () => {
        managerOpen = true;
        managerOpenStarted.resolve();
        await managerOpenCanFinish.promise;
      },
    }),
  });
  const harness = renderLiveAdapterHarness({ docManager });
  let openResult!: Promise<string>;

  act(() => {
    openResult = harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
      fileName: "Local.pdf",
      openDocumentIds: ["viewer-temp"],
      tempId: "viewer-temp",
    });
  });

  await managerOpenStarted.promise;
  harness.rerender({ projectId: "project-2" });

  await act(async () => {
    managerOpenCanFinish.resolve();
    await assert.rejects(openResult, {
      name: "AbortError",
      message: "PDF preview open was interrupted.",
    });
  });

  assert.equal(
    harness.runtime.bufferCacheRef.current.has("viewer-temp"),
    false,
  );
  assert.deepEqual(closedDocumentIds, ["viewer-temp"]);
  assertNoViewerDocument(harness.runtime.viewerStateRef.current, "viewer-temp");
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
  const { adapter, runtime } = renderAdapterHarness({
    docManager: createDocumentManager({
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
  });

  await assert.rejects(
    () => adapter.actions.openBackendDocument(documentFixture("backend-doc")),
    { message: "PDF unavailable" },
  );

  assert.equal(openBufferCalls, 0);
  assert.equal(
    runtime.viewerStateRef.current.documents["backend-doc"],
    undefined,
  );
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
  const { adapter, runtime } = renderAdapterHarness({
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
    () => adapter.actions.openBackendDocument(documentFixture("backend-doc")),
    { message: "Viewer rejected PDF" },
  );

  assert.equal(fetchCalls, 1);
  assert.equal(openBufferCalls, 1);
  assert.equal(
    runtime.viewerStateRef.current.documents["backend-doc"],
    undefined,
  );
  assert.equal(consoleError.mock.callCount(), 1);
});

test("PDF adapter keeps successful open value when post-open sync throws", async (t) => {
  const originalFetch = globalThis.fetch;
  const consoleError = t.mock.method(console, "error", () => {});
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  const { adapter, runtime } = renderAdapterHarness({
    docManager: createDocumentManager({
      getOpenDocuments: () => {
        throw new Error("Manager sync failed");
      },
      openDocumentBuffer: () => {
        openBufferCalls += 1;
        return { toPromise: async () => undefined };
      },
    }),
  });

  const result = await adapter.actions.openBackendDocument(
    documentFixture("backend-doc"),
  );

  assert.equal(result, "backend-doc");
  assert.equal(openBufferCalls, 1);
  assert.equal(
    runtime.viewerStateRef.current.documents["backend-doc"],
    undefined,
  );
  assert.equal(consoleError.mock.callCount(), 1);
});

test("PDF adapter dedupes concurrent backend opens with a shared promise", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  const pdfResponse = createDeferred<Response>();
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return pdfResponse.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let openBufferCalls = 0;
  let opened = false;
  const { adapter, runtime } = renderAdapterHarness({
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

  const firstOpen = adapter.actions.openBackendDocument(
    documentFixture("backend-doc"),
  );
  await waitFor(() => assert.equal(fetchCalls, 1));
  const secondOpen = adapter.actions.openBackendDocument(
    documentFixture("backend-doc"),
  );
  pdfResponse.resolve(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));

  assert.deepEqual(await Promise.all([firstOpen, secondOpen]), [
    "backend-doc",
    "backend-doc",
  ]);
  assert.equal(fetchCalls, 1);
  assert.equal(openBufferCalls, 1);
  assert.equal(
    runtime.viewerStateRef.current.documents["backend-doc"],
    undefined,
  );
});

test("PDF adapter returns null for a backend open cancelled by reset", async (t) => {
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

  let cancelledOpen!: Promise<string | null>;
  act(() => {
    cancelledOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => assert.equal(pdfResponses.length, 1));
  harness.rerender({ projectId: "project-2" });
  harness.markViewerReady();

  let currentOpen!: Promise<string | null>;
  act(() => {
    currentOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => assert.equal(pdfResponses.length, 2));

  let cancelledResult: string | null = "unexpected";
  await act(async () => {
    pdfResponses[0].resolve(
      new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
    );
    cancelledResult = await cancelledOpen;
  });
  assert.equal(cancelledResult, null);

  let dedupedCurrentOpen!: Promise<string | null>;
  act(() => {
    dedupedCurrentOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
    );
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(pdfResponses.length, 2);

  let currentResults: Array<string | null> = [];
  await act(async () => {
    pdfResponses[1].resolve(
      new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
    );
    currentResults = await Promise.all([currentOpen, dedupedCurrentOpen]);
  });

  assert.deepEqual(currentResults, ["backend-doc", "backend-doc"]);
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
  const { adapter, runtime } = renderAdapterHarness({
    docManager: createDocumentManager(),
  });

  await assert.doesNotReject(() =>
    adapter.actions.openDocument(documentFixture("backend-doc")),
  );

  assert.equal(
    runtime.viewerStateRef.current.documents["backend-doc"],
    undefined,
  );
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("PDF adapter openDocument remains UI-safe when sync throws for an already-open document", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const { adapter } = renderAdapterHarness({
    docManager: createDocumentManager({
      getOpenDocuments: () => {
        throw new Error("Manager sync failed");
      },
      isDocumentOpen: () => true,
    }),
  });

  await assert.doesNotReject(() =>
    adapter.actions.openDocument(documentFixture("backend-doc")),
  );
  assert.equal(consoleError.mock.callCount(), 1);
});

function assertNoViewerDocument(
  viewerState: ViewerState,
  viewerDocumentId: string,
): void {
  assert.equal(viewerState.openDocumentIds.includes(viewerDocumentId), false);
  assert.equal(viewerState.documents[viewerDocumentId], undefined);
}
