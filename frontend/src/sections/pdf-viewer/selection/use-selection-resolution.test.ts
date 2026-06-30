import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useEffect, type RefObject } from "react";
import { act, render } from "@testing-library/react";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { SelectionProvider, useSelection } from "@/providers/selection";
import type {
  PdfFormattedSelection,
  PdfSelectionChange,
  PdfSelectionReader,
} from "@/sections/pdf-viewer/adapter/types";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { useSelectionResolution } from "./use-selection-resolution";

type SelectionControls = ReturnType<typeof useSelectionResolution>;

type FetchCall = {
  bodyText: string;
  method: string;
  signal: AbortSignal;
  url: string;
};

type HighlightEvent =
  | { target: ClearDocumentHighlightsTarget; type: "clear" }
  | {
      documentId: string;
      regions: DrawableHighlightRegion[];
      type: "highlight";
    };

const rawSelectionPages = [
  {
    page_index: 0,
    rects: [
      {
        x0: 1,
        x1: 11,
        y0: 2,
        y1: 22,
      },
    ],
  },
];

const formattedSelection: PdfFormattedSelection[] = [
  {
    pageIndex: 0,
    rect: {
      origin: { x: 1, y: 2 },
      size: { width: 10, height: 20 },
    },
    segmentRects: [],
  },
];

const existingPendingSelection: PendingSelection = createPendingSelection({
  identity: {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  },
  document_title: "Active Paper.pdf",
  pages: rawSelectionPages,
  text: "Existing selection",
});

const unrelatedPendingSelection: PendingSelection = createPendingSelection({
  identity: {
    type: "backend",
    backendDocumentId: "other-backend-doc",
    viewerDocumentId: "other-viewer-doc",
  },
  document_title: "Other Paper.pdf",
  pages: rawSelectionPages,
  text: "Other selection",
});

function createDeferred<T>(): {
  promise: Promise<T>;
  reject: (reason?: unknown) => void;
  resolve: (value: T | PromiseLike<T>) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function createRef<T>(current: T): RefObject<T> {
  return { current };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    headers: { "content-type": "application/json" },
    status,
  });
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

async function captureCall(
  input: RequestInfo | URL,
  init?: RequestInit,
): Promise<FetchCall> {
  const request = input instanceof Request ? input : new Request(input, init);
  return {
    bodyText: await request.clone().text(),
    method: request.method,
    signal: request.signal,
    url: request.url,
  };
}

function installSelectionResolveFetch(
  t: { after: (fn: () => void) => void },
  responseForCall: (
    callCount: number,
    call: FetchCall,
  ) => Promise<Response> | Response,
): FetchCall[] {
  const calls: FetchCall[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const call = await captureCall(input, init);
    calls.push(call);
    return responseForCall(calls.length, call);
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  return calls;
}

async function waitFor(assertion: () => void): Promise<void> {
  let lastError: unknown;
  for (let attempt = 0; attempt < 20; attempt += 1) {
    try {
      assertion();
      return;
    } catch (error) {
      lastError = error;
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  throw lastError;
}

function resolvedSelectionResponse(overrides: Record<string, unknown> = {}) {
  return {
    document_id: "backend-doc",
    line_regions: [],
    matched_blocks_by_page: [],
    matched_page_indices: [0],
    raw_pdf_text: "Raw PDF text",
    resolution_method: "selection_alignment",
    sentence_indices: [2],
    source_offsets: { end: 30, start: 10 },
    text: "Resolved markdown",
    text_match_score: 0.95,
    ...overrides,
  };
}

function createSelectionReader({
  formattedSelections = formattedSelection,
  selectedTextPromise,
  textSegments = ["Raw PDF text"],
}: {
  formattedSelections?: PdfFormattedSelection[];
  selectedTextPromise?: Promise<string[]>;
  textSegments?: string[];
} = {}): PdfSelectionReader {
  return {
    getFormattedSelection: () => formattedSelections,
    getSelectedText: () => selectedTextPromise ?? Promise.resolve(textSegments),
  };
}

function selectionChange({
  documentId = "viewer-doc",
  hasSelection = true,
  reader = createSelectionReader(),
}: Partial<PdfSelectionChange> = {}): PdfSelectionChange {
  return { documentId, hasSelection, reader };
}

function syncedLocalDocument(options: {
  backendDocumentId: string;
  name: string;
  viewerId: string;
}): ViewerState["documents"][string] {
  return createLocalUploadViewerDocumentSnapshot({
    viewerId: options.viewerId,
    name: options.name,
    status: "loaded",
    error: null,
  });
}

function createSelectionHarness({
  apiUrl = "http://api.test",
  initialPendingSelection = null,
  localUploadBackendDocumentIds = { "viewer-doc": "backend-doc" },
  openDocumentIds,
  viewerDocuments = {
    "viewer-doc": syncedLocalDocument({
      backendDocumentId: "backend-doc",
      name: "Active Paper.pdf",
      viewerId: "viewer-doc",
    }),
  },
}: {
  apiUrl?: string;
  initialPendingSelection?: PendingSelection | null;
  localUploadBackendDocumentIds?: Record<string, string>;
  openDocumentIds?: string[];
  viewerDocuments?: ViewerState["documents"];
} = {}): {
  controls: SelectionControls;
  getPendingSelection: () => PendingSelection | null;
  highlightEvents: HighlightEvent[];
  rerender: (options?: {
    apiUrl?: string;
    localUploadBackendDocumentIds?: Record<string, string>;
    openDocumentIds?: string[];
    viewerDocuments?: ViewerState["documents"];
  }) => void;
  unmount: () => void;
} {
  let pendingSelection = initialPendingSelection;
  let seededPendingSelection = false;
  let currentApiUrl = apiUrl;
  const highlightEvents: HighlightEvent[] = [];
  const viewerDocumentsRef = createRef(viewerDocuments);
  const localUploadBackendDocumentIdsRef = createRef(
    localUploadBackendDocumentIds,
  );
  let currentOpenDocumentIds = openDocumentIds ?? Object.keys(viewerDocuments);
  let controls: SelectionControls | null = null;

  function Harness() {
    const {
      clearPendingSelectionForDocument,
      pendingSelection: providerPendingSelection,
      setPendingSelection,
    } = useSelection();

    pendingSelection = providerPendingSelection;

    useEffect(() => {
      if (seededPendingSelection) {
        return;
      }
      seededPendingSelection = true;
      setPendingSelection(initialPendingSelection);
    }, [setPendingSelection]);

    controls = useSelectionResolution({
      apiUrl: currentApiUrl,
      clearPendingSelectionForDocument: (identity) => {
        act(() => {
          clearPendingSelectionForDocument(identity);
        });
      },
      clearDocumentHighlights: (target) => {
        highlightEvents.push({ target, type: "clear" });
      },
      highlightOpenDocumentRegions: (documentId, regions) => {
        highlightEvents.push({ documentId, regions, type: "highlight" });
      },
      localUploadBackendDocumentIdsRef,
      setPendingSelection: (action) => {
        act(() => {
          setPendingSelection(action);
        });
      },
      viewerState: {
        activeDocumentId: currentOpenDocumentIds[0] ?? null,
        openDocumentIds: currentOpenDocumentIds,
        documents: viewerDocumentsRef.current,
      },
      getViewerDocuments: () => viewerDocumentsRef.current,
    });
    return null;
  }

  const renderResult = render(
    createElement(SelectionProvider, null, createElement(Harness)),
  );
  assert.ok(controls);

  return {
    controls,
    getPendingSelection: () => pendingSelection,
    highlightEvents,
    rerender: (options = {}) => {
      currentApiUrl = options.apiUrl ?? currentApiUrl;
      if (options.viewerDocuments) {
        viewerDocumentsRef.current = options.viewerDocuments;
      }
      if (options.localUploadBackendDocumentIds) {
        localUploadBackendDocumentIdsRef.current =
          options.localUploadBackendDocumentIds;
      }
      currentOpenDocumentIds =
        options.openDocumentIds ?? currentOpenDocumentIds;
      act(() => {
        renderResult.rerender(
          createElement(SelectionProvider, null, createElement(Harness)),
        );
      });
      assert.ok(controls);
    },
    unmount: () => {
      act(() => {
        renderResult.unmount();
      });
    },
  };
}

test("selection resolution posts raw geometry and applies expanded resolved metadata", async (t) => {
  const calls = installSelectionResolveFetch(t, () =>
    jsonResponse(
      resolvedSelectionResponse({
        debug_metrics: {
          resolution_method: "selection_alignment",
          text_match_score: 0.95,
        },
        line_regions: [
          {
            bbox_2d: ["11", "12", "13", "14"],
            page_index: 1,
          },
        ],
        resolved_pages: [
          {
            page_index: 1,
            rects: [{ x0: 4, x1: 6, y0: 5, y1: 7 }],
          },
        ],
        selection_expansion: {
          expanded_offsets: { end: 60, start: 10 },
          expanded_statement_indices: [2],
          expanded_statement_names: ["Theorem 2"],
          original_offsets: { end: 30, start: 10 },
          threshold: 0.5,
        },
        statements: [
          {
            coverage: 0.75,
            matched_parts: ["statement"],
            name: "Theorem 2",
            reference_names: ["Lemma 1"],
            references: [1],
            statement_index: 2,
            used_by: [3],
            used_by_names: ["Corollary 3"],
          },
        ],
      }),
    ),
  );
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness();

  await controls.syncPendingSelection(selectionChange());

  assert.equal(calls.length, 1);
  assert.equal(
    calls[0].url,
    "http://api.test/api/v1/documents/backend-doc/selection/resolve",
  );
  assert.equal(calls[0].method, "POST");
  assert.deepEqual(JSON.parse(calls[0].bodyText), {
    pages: rawSelectionPages,
    text: "Raw PDF text",
  });
  assert.deepEqual(highlightEvents, [
    {
      documentId: "viewer-doc",
      regions: [{ bbox_2d: [11, 12, 13, 14], page_index: 1 }],
      type: "highlight",
    },
  ]);
  assert.deepEqual(getPendingSelection(), {
    debug_metrics: {
      resolution_method: "selection_alignment",
      text_match_score: 0.95,
    },
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc",
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: [{ page_index: 1, rects: [{ x0: 4, x1: 6, y0: 5, y1: 7 }] }],
    raw_pdf_text: "Raw PDF text",
    selection_expansion: {
      expanded_offsets: { end: 60, start: 10 },
      expanded_statement_indices: [2],
      expanded_statement_names: ["Theorem 2"],
      original_offsets: { end: 30, start: 10 },
      threshold: 0.5,
    },
    sentence_indices: [2],
    source_offsets: { end: 30, start: 10 },
    statements: [
      {
        coverage: 0.75,
        matched_parts: ["statement"],
        name: "Theorem 2",
        reference_names: ["Lemma 1"],
        references: [1],
        statement_index: 2,
        used_by: [3],
        used_by_names: ["Corollary 3"],
      },
    ],
    text: "Resolved markdown",
  });
});

test("resolved selections without expansion clear transient viewer highlights", async (t) => {
  installSelectionResolveFetch(t, () =>
    jsonResponse(resolvedSelectionResponse()),
  );
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness();

  await controls.syncPendingSelection(selectionChange());

  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
  assert.deepEqual(getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(getPendingSelection()?.text, "Resolved markdown");
});

test("invalid resolved selections fall back before applying expanded highlights", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  installSelectionResolveFetch(t, () =>
    jsonResponse(
      resolvedSelectionResponse({
        line_regions: [{ bbox_2d: [11, 12, 13, 14], page_index: 1 }],
        resolved_pages: [
          { page_index: 1, rects: [{ x0: 4, x1: 4, y0: 5, y1: 7 }] },
        ],
        selection_expansion: {
          expanded_offsets: { end: 60, start: 10 },
          expanded_statement_indices: [2],
          expanded_statement_names: ["Theorem 2"],
          original_offsets: { end: 30, start: 10 },
          threshold: 0.5,
        },
      }),
    ),
  );
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness();

  await controls.syncPendingSelection(selectionChange());

  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    "Selection resolution failed",
  );
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
  assert.deepEqual(getPendingSelection(), {
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc",
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: rawSelectionPages,
    text: "Raw PDF text",
  });
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Selection resolution failed");
  assert.equal(
    toastEntry.description,
    "Using raw PDF text because OCR or alignment is unavailable.",
  );
});

test("local-only selections preserve explicit viewer identity without backend resolution", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Local-only selection should not call the backend");
  });
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness({
      viewerDocuments: {
        "viewer-local": createLocalUploadViewerDocumentSnapshot({
          viewerId: "viewer-local",
          name: "Local Paper.pdf",
          status: "loaded",
          error: null,
        }),
      },
    });

  await controls.syncPendingSelection(
    selectionChange({ documentId: "viewer-local" }),
  );

  assert.equal(calls.length, 0);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-local" },
      type: "clear",
    },
  ]);
  assert.deepEqual(getPendingSelection(), {
    identity: {
      type: "viewer",
      viewerDocumentId: "viewer-local",
    },
    document_title: "Local Paper.pdf",
    pages: rawSelectionPages,
    text: "Raw PDF text",
  });
});

test("malformed viewer selection clears pending selection and viewer highlights", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Malformed selection should not call the backend");
  });
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness({
      initialPendingSelection: existingPendingSelection,
    });

  await controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        formattedSelections: [
          {
            pageIndex: 0,
            rect: {},
            segmentRects: [],
          },
        ],
      }),
    }),
  );

  assert.equal(calls.length, 0);
  assert.equal(getPendingSelection(), null);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});

test("selected-text capture failure clears pending selection and viewer highlights", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Capture failure should not call the backend");
  });
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness({
      initialPendingSelection: existingPendingSelection,
    });

  await controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        selectedTextPromise: Promise.reject(new Error("Capture failed")),
      }),
    }),
  );

  assert.equal(calls.length, 0);
  assert.equal(getPendingSelection(), null);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});

test("selected-text capture failure preserves unrelated pending selection", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Capture failure should not call the backend");
  });
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness({
      initialPendingSelection: unrelatedPendingSelection,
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

  await controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        selectedTextPromise: Promise.reject(new Error("Capture failed")),
      }),
    }),
  );

  assert.equal(calls.length, 0);
  assert.equal(getPendingSelection(), unrelatedPendingSelection);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});

test("backend resolution failure preserves raw PDF selection as mapped fallback", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Backend unavailable");
  });
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness();

  await controls.syncPendingSelection(selectionChange());

  assert.equal(calls.length, 1);
  assert.deepEqual(JSON.parse(calls[0].bodyText), {
    pages: rawSelectionPages,
    text: "Raw PDF text",
  });
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(
    consoleError.mock.calls[0]?.arguments[0],
    "Selection resolution failed",
  );
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
  assert.deepEqual(getPendingSelection(), {
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc",
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: rawSelectionPages,
    text: "Raw PDF text",
  });
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Selection resolution failed");
  assert.equal(
    toastEntry.description,
    "Using raw PDF text because OCR or alignment is unavailable.",
  );
});

test("stale selected-text capture does not resolve or mutate after cancel", async (t) => {
  const calls = installSelectionResolveFetch(t, () => {
    throw new Error("Stale capture should not call the backend");
  });
  const selectedText = createDeferred<string[]>();
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness({
      initialPendingSelection: existingPendingSelection,
    });

  const staleSync = controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        selectedTextPromise: selectedText.promise,
      }),
    }),
  );
  await controls.syncPendingSelection(selectionChange({ hasSelection: false }));

  selectedText.resolve(["Raw PDF text"]);
  await staleSync;

  assert.equal(calls.length, 0);
  assert.equal(getPendingSelection(), null);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});

test("new selection aborts previous backend resolution and applies the latest result", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const staleBackendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, (callCount) => {
    if (callCount === 1) {
      return staleBackendResponse.promise;
    }
    return jsonResponse(
      resolvedSelectionResponse({
        text: "Latest resolved markdown",
      }),
    );
  });
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness();

  const staleSync = controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(calls[0].signal.aborted, false);

  await controls.syncPendingSelection(
    selectionChange({
      reader: createSelectionReader({
        textSegments: ["New raw PDF text"],
      }),
    }),
  );

  assert.equal(calls.length, 2);
  assert.equal(calls[0].signal.aborted, true);
  assert.equal(calls[1].signal.aborted, false);
  assert.equal(getPendingSelection()?.text, "Latest resolved markdown");

  staleBackendResponse.reject(new DOMException("Aborted", "AbortError"));
  await staleSync;

  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});

test("aborted backend resolution after selection loss is silent", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness();

  const staleSync = controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(calls[0].signal.aborted, false);
  await controls.syncPendingSelection(selectionChange({ hasSelection: false }));
  assert.equal(calls[0].signal.aborted, true);

  backendResponse.reject(new DOMException("Aborted", "AbortError"));
  await staleSync;

  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(getPendingSelection(), null);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});

test("API URL change aborts in-flight backend resolution without fallback", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness();

  const pendingSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(calls[0].signal.aborted, false);

  harness.rerender({ apiUrl: "http://next-api.test" });

  assert.equal(calls[0].signal.aborted, true);
  backendResponse.reject(new DOMException("Aborted", "AbortError"));
  await pendingSync;

  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.highlightEvents, []);
});

test("closing selected document aborts in-flight resolution without restoring pending selection or highlights", async (t) => {
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness();

  const pendingSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(calls[0].signal.aborted, false);

  harness.rerender({ openDocumentIds: [] });

  assert.equal(calls[0].signal.aborted, true);
  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.highlightEvents, []);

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
  assert.deepEqual(harness.highlightEvents, []);
});

test("unmount aborts in-flight backend resolution without fallback", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const harness = createSelectionHarness();

  const pendingSync = harness.controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(calls[0].signal.aborted, false);

  harness.unmount();

  assert.equal(calls[0].signal.aborted, true);
  backendResponse.reject(new DOMException("Aborted", "AbortError"));
  await pendingSync;

  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("selection loss for an unrelated document preserves active backend resolution", async (t) => {
  const backendResponse = createDeferred<Response>();
  const calls = installSelectionResolveFetch(t, () => backendResponse.promise);
  const { controls, getPendingSelection, highlightEvents } =
    createSelectionHarness({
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

  const pendingSync = controls.syncPendingSelection(selectionChange());
  await waitFor(() => assert.equal(calls.length, 1));

  await controls.syncPendingSelection(
    selectionChange({
      documentId: "other-viewer-doc",
      hasSelection: false,
    }),
  );

  assert.equal(calls[0].signal.aborted, false);
  assert.equal(getPendingSelection(), null);
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "other-viewer-doc" },
      type: "clear",
    },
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

  assert.deepEqual(getPendingSelection()?.identity, {
    type: "backend",
    backendDocumentId: "backend-doc",
    viewerDocumentId: "viewer-doc",
  });
  assert.equal(getPendingSelection()?.text, "Resolved markdown");
  assert.deepEqual(highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "other-viewer-doc" },
      type: "clear",
    },
    {
      documentId: "viewer-doc",
      regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
      type: "highlight",
    },
  ]);
});

test("selection loss clears pending selection state and viewer highlights", async () => {
  const harness = createSelectionHarness({
    initialPendingSelection: existingPendingSelection,
  });

  await harness.controls.syncPendingSelection(
    selectionChange({ hasSelection: false }),
  );

  assert.equal(harness.getPendingSelection(), null);
  assert.deepEqual(harness.highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});

test("selection loss preserves pending selection for a different document", async () => {
  const harness = createSelectionHarness({
    initialPendingSelection: unrelatedPendingSelection,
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

  await harness.controls.syncPendingSelection(
    selectionChange({ hasSelection: false }),
  );

  assert.equal(harness.getPendingSelection(), unrelatedPendingSelection);
  assert.deepEqual(harness.highlightEvents, [
    {
      target: { type: "viewer", viewerDocumentId: "viewer-doc" },
      type: "clear",
    },
  ]);
});
