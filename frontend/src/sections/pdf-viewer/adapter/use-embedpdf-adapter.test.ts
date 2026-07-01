import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { toast, type ToastT } from "sonner";

import type {
  DocumentManagerCapability,
  EmbedPdfDocumentState,
  PluginRegistry,
} from "@/sections/pdf-viewer/adapter/embedpdf-capabilities";
import type { PdfAdapterState } from "./types";
import {
  createDeferred,
  documentFixture,
  waitFor,
} from "@/sections/pdf-viewer/test-utils";
import { PAGE_RESTORE_STALE_EVENT_WINDOW_MS } from "./page-restore-state";
import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";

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

type PageEvent = { documentId: string; pageNumber: number };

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
  docManager: DocumentManagerCapability;
  projectId?: string;
}) {
  return renderLiveAdapterHarness(options);
}

function renderLiveAdapterHarness(options: {
  apiUrl?: string;
  docManager: DocumentManagerCapability;
  projectId?: string;
  scroll?: ScrollCapability;
}): {
  readonly adapter: ReturnType<typeof useEmbedPdfAdapter>;
  markViewerReady: () => void;
  rerender: (next: { apiUrl?: string; projectId?: string }) => void;
} {
  let adapter!: ReturnType<typeof useEmbedPdfAdapter>;
  let apiUrl = options.apiUrl ?? "http://api.test";
  let projectId = options.projectId ?? "project-1";

  function Harness(props: { apiUrl: string; projectId: string }) {
    adapter = useEmbedPdfAdapter({
      apiUrl: props.apiUrl,
      handleAnnotationEvent: noop,
      projectId: props.projectId,
      syncPendingSelection: noopSyncPendingSelection,
    });
    return null;
  }

  const view = render(createElement(Harness, { apiUrl, projectId }));
  const markViewerReady = () => {
    act(() => {
      adapter.viewerMount.onViewerReady(
        createRegistry({
          "document-manager": plugin(options.docManager),
          ...(options.scroll ? { scroll: plugin(options.scroll) } : {}),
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
  };
}

function createPageRestoreDocumentManager(): DocumentManagerCapability {
  const openDocuments = new Map<string, EmbedPdfDocumentState>();
  let activeDocumentId: string | null = null;
  const openedListeners: Array<(document: EmbedPdfDocumentState) => void> = [];
  const closedListeners: Array<(documentId: string) => void> = [];

  return {
    closeDocument: (documentId) => ({
      toPromise: async () => {
        openDocuments.delete(documentId);
        if (activeDocumentId === documentId) {
          activeDocumentId = openDocuments.keys().next().value ?? null;
        }
        closedListeners.forEach((listener) => listener(documentId));
      },
    }),
    getActiveDocumentId: () => activeDocumentId,
    getDocumentOrder: () => [...openDocuments.keys()],
    getOpenDocuments: () => [...openDocuments.values()],
    isDocumentOpen: (documentId) => openDocuments.has(documentId),
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: (listener) => {
      closedListeners.push(listener);
      return () => {};
    },
    onDocumentError: () => () => {},
    onDocumentOpened: (listener) => {
      openedListeners.push(listener);
      return () => {};
    },
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: ({ autoActivate, documentId, name }) => ({
      toPromise: async () => {
        const id = documentId ?? "generated-document";
        const document = {
          id,
          name,
          status: "loaded",
          error: null,
        } satisfies EmbedPdfDocumentState;
        openDocuments.set(id, document);
        if (autoActivate) {
          activeDocumentId = id;
        }
        await Promise.resolve();
        openedListeners.forEach((listener) => listener(document));
      },
    }),
    setActiveDocument: (documentId) => {
      if (openDocuments.has(documentId)) {
        activeDocumentId = documentId;
      }
    },
  };
}

function createScrollHarness(): {
  scroll: ScrollCapability;
  scrollCalls: Array<{ documentId: string; pageNumber: number }>;
  triggerLayoutReady: (event: PageEvent) => void;
  triggerPageChange: (event: PageEvent) => void;
} {
  const currentPages: Record<string, number> = {};
  const layoutReadyListeners: Array<(event: PageEvent) => void> = [];
  const pageChangeListeners: Array<(event: PageEvent) => void> = [];
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => currentPages[documentId] ?? 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        currentPages[documentId] = pageNumber;
        scrollCalls.push({ documentId, pageNumber });
      },
    }),
    onLayoutReady: (listener: (event: PageEvent) => void) => {
      layoutReadyListeners.push(listener);
      return () => {};
    },
    onPageChange: (listener: (event: PageEvent) => void) => {
      pageChangeListeners.push(listener);
      return () => {};
    },
  } as unknown as ScrollCapability;

  return {
    scroll,
    scrollCalls,
    triggerLayoutReady: (event) => {
      act(() => {
        layoutReadyListeners.forEach((listener) => listener(event));
      });
    },
    triggerPageChange: (event) => {
      act(() => {
        currentPages[event.documentId] = event.pageNumber;
        pageChangeListeners.forEach((listener) => listener(event));
      });
    },
  };
}

function installPdfFetch(t: { after: (callback: () => void) => void }) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
}

test("PDF adapter restored backend page ignores immediate stale page-one reports and accepts later page changes", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createPageRestoreDocumentManager(),
    scroll: scroll.scroll,
  });

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    );
  });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.state.openViewerDocumentIds, [
      "backend-doc",
    ]);
    assert.equal(harness.adapter.state.activeViewerDocumentId, "backend-doc");
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      4,
    );
  });
  assert.deepEqual(scroll.scrollCalls, [
    { documentId: "backend-doc", pageNumber: 4 },
  ]);

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      4,
    );
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 2 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      2,
    );
  });
});

test("PDF adapter accepts page one reports after the stale restore guard expires", async (t) => {
  installPdfFetch(t);
  let nowMs = 10_000;
  t.mock.method(Date, "now", () => nowMs);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createPageRestoreDocumentManager(),
    scroll: scroll.scroll,
  });

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    );
  });

  await waitFor(() => {
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      4,
    );
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      4,
    );
  });

  nowMs += PAGE_RESTORE_STALE_EVENT_WINDOW_MS + 1;
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      1,
    );
  });
});

test("PDF adapter layout-ready restore keeps the requested target page", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createPageRestoreDocumentManager(),
    scroll: scroll.scroll,
  });

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 5 },
    );
  });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.state.openViewerDocumentIds, [
      "backend-doc",
    ]);
  });

  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      5,
    );
  });
  assert.equal(
    scroll.scrollCalls.some(
      (call) => call.documentId === "backend-doc" && call.pageNumber === 5,
    ),
    true,
  );
});

test("PDF adapter ignores late page reports for closed backend documents", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createPageRestoreDocumentManager(),
    scroll: scroll.scroll,
  });

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    );
  });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.state.openViewerDocumentIds, [
      "backend-doc",
    ]);
    assert.equal(harness.adapter.state.activeViewerDocumentId, "backend-doc");
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      4,
    );
  });

  await act(async () => {
    await harness.adapter.actions.closeDocument("backend-doc");
  });
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 9 });

  await waitFor(() => {
    assertNoViewerDocument(harness.adapter.state, "backend-doc");
    assert.equal(
      harness.adapter.state.pageByViewerDocumentId["backend-doc"],
      undefined,
    );
  });
});

test("PDF adapter close removes only the closed backend document from public state", async () => {
  const documentId = "backend-doc";
  const otherDocumentId = "other-backend-doc";
  let openDocumentIds = [documentId, otherDocumentId];
  let activeDocumentId: string | null = documentId;
  const documentsById: Record<string, EmbedPdfDocumentState> = {
    [documentId]: {
      id: documentId,
      name: "Backend.pdf",
      status: "loaded",
      error: null,
    },
    [otherDocumentId]: {
      id: otherDocumentId,
      name: "Other.pdf",
      status: "loaded",
      error: null,
    },
  };
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        openDocumentIds = openDocumentIds.filter(
          (candidateId) => candidateId !== closedDocumentId,
        );
        if (activeDocumentId === closedDocumentId) {
          activeDocumentId = openDocumentIds[0] ?? null;
        }
      },
    }),
    getActiveDocumentId: () => activeDocumentId,
    getDocumentOrder: () => [...openDocumentIds],
    getOpenDocuments: () =>
      openDocumentIds.map((openDocumentId) => documentsById[openDocumentId]),
    isDocumentOpen: (candidateId) => openDocumentIds.includes(candidateId),
  });
  const harness = renderLiveAdapterHarness({ docManager });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.state.openViewerDocumentIds, [
      documentId,
      otherDocumentId,
    ]);
    assert.equal(harness.adapter.state.activeViewerDocumentId, documentId);
    assert.equal(harness.adapter.actions.isDocumentOpen(documentId), true);
  });

  await act(async () => {
    await harness.adapter.actions.closeDocument(documentId);
  });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.state.openViewerDocumentIds, [
      otherDocumentId,
    ]);
    assert.equal(
      harness.adapter.state.activeViewerDocumentId,
      otherDocumentId,
    );
    assert.equal(harness.adapter.actions.isDocumentOpen(documentId), false);
    assert.equal(
      harness.adapter.actions.isDocumentOpen(otherDocumentId),
      true,
    );
    assert.equal(harness.adapter.state.openDocuments[documentId], undefined);
    assert.deepEqual(harness.adapter.state.openDocuments[otherDocumentId], {
      id: otherDocumentId,
      name: "Other.pdf",
      status: "loaded",
      error: null,
      source: "project",
      backendDocumentId: otherDocumentId,
    });
  });
});

test("PDF adapter close stays UI-safe when post-close manager sync throws", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const documentId = "backend-doc";
  let open = true;
  const docManager = createDocumentManager({
    closeDocument: () => ({
      toPromise: async () => {
        open = false;
      },
    }),
    getActiveDocumentId: () => (open ? documentId : null),
    getDocumentOrder: () => (open ? [documentId] : []),
    getOpenDocuments: () => {
      if (!open) {
        throw new Error("Manager sync failed");
      }
      return [
        {
          id: documentId,
          name: "Backend.pdf",
          status: "loaded",
          error: null,
        },
      ];
    },
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
  });
  const harness = renderLiveAdapterHarness({ docManager });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.state.openViewerDocumentIds, [
      documentId,
    ]);
    assert.equal(harness.adapter.state.activeViewerDocumentId, documentId);
    assert.equal(harness.adapter.actions.isDocumentOpen(documentId), true);
  });

  await act(async () => {
    await assert.doesNotReject(() =>
      harness.adapter.actions.closeDocument(documentId),
    );
  });

  assert.equal(consoleError.mock.callCount(), 1);
  assert.deepEqual(consoleError.mock.calls[0]?.arguments.slice(0, 1), [
    "Failed to sync PDF viewer state",
  ]);
  assert.deepEqual(harness.adapter.state.openViewerDocumentIds, []);
  assert.equal(harness.adapter.state.activeViewerDocumentId, null);
  assert.equal(harness.adapter.state.openDocuments[documentId], undefined);
  assert.equal(harness.adapter.actions.isDocumentOpen(documentId), false);
});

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

  await act(async () => {
    await harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(buffer),
      fileName: "Local.pdf",
      tempId: "viewer-temp",
    });
  });

  assert.deepEqual(openCalls, [
    {
      autoActivate: true,
      buffer,
      documentId: "viewer-temp",
      name: "Local.pdf",
    },
  ]);
  await waitFor(() => {
    assert.deepEqual(harness.adapter.state.openViewerDocumentIds, [
      "backend-doc",
      "viewer-temp",
    ]);
    assert.equal(harness.adapter.state.activeViewerDocumentId, "viewer-temp");
    assert.equal(
      harness.adapter.state.openDocuments["viewer-temp"].status,
      "loaded",
    );
  });
});

test("PDF adapter cleans local preview artifacts when reset before viewer open", async () => {
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferRead = createDeferred<ArrayBuffer>();
  const docManager = createDocumentManager({
    openDocumentBuffer: () => {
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
      tempId: "viewer-temp",
    });
  });

  await waitFor(() =>
    assert.equal(
      harness.adapter.state.openViewerDocumentIds.includes("viewer-temp"),
      true,
    ),
  );
  harness.rerender({ projectId: "project-2" });

  await act(async () => {
    bufferRead.resolve(buffer);
    await assert.doesNotReject(() => openResult);
  });

  assertNoViewerDocument(harness.adapter.state, "viewer-temp");
});

test("PDF adapter removes visible preview when reset after viewer open starts", async () => {
  let managerOpen = false;
  const managerOpenStarted = createDeferred<void>();
  const managerOpenCanFinish = createDeferred<void>();
  const docManager = createDocumentManager({
    closeDocument: () => {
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
      tempId: "viewer-temp",
    });
  });

  await managerOpenStarted.promise;
  harness.rerender({ projectId: "project-2" });

  await act(async () => {
    managerOpenCanFinish.resolve();
    await assert.doesNotReject(() => openResult);
  });

  assertNoViewerDocument(harness.adapter.state, "viewer-temp");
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
  const { adapter } = renderAdapterHarness({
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
  const { adapter } = renderAdapterHarness({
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
  const { adapter } = renderAdapterHarness({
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
    adapter.actions.openBackendDocument(documentFixture("backend-doc")),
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
  await waitFor(() => assert.equal(pdfResponses.length, 1));
  harness.rerender({ projectId: "project-2" });
  harness.markViewerReady();

  let currentOpen!: Promise<void>;
  act(() => {
    currentOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => assert.equal(pdfResponses.length, 2));

  await act(async () => {
    pdfResponses[0].resolve(
      new Response(new Uint8Array([1, 2, 3]), { status: 200 }),
    );
    await cancelledOpen;
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(harness.adapter.state.openViewerDocumentIds, []);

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
  const { adapter } = renderAdapterHarness({
    docManager: createDocumentManager(),
  });

  await assert.doesNotReject(() =>
    adapter.actions.openDocument(documentFixture("backend-doc")),
  );

  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("PDF adapter openDocument remains UI-safe when sync throws for an already-open document", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  let syncShouldThrow = false;
  const { adapter } = renderAdapterHarness({
    docManager: createDocumentManager({
      getOpenDocuments: () => {
        if (!syncShouldThrow) {
          return [];
        }
        throw new Error("Manager sync failed");
      },
      isDocumentOpen: () => true,
    }),
  });

  syncShouldThrow = true;
  await assert.doesNotReject(() =>
    adapter.actions.openDocument(documentFixture("backend-doc")),
  );
  assert.equal(consoleError.mock.callCount(), 1);
});

function assertNoViewerDocument(
  viewerState: PdfAdapterState,
  viewerDocumentId: string,
): void {
  assert.equal(
    viewerState.openViewerDocumentIds.includes(viewerDocumentId),
    false,
  );
  assert.equal(viewerState.openDocuments[viewerDocumentId], undefined);
}
