import assert from "node:assert/strict";
import { test } from "node:test";

import type { ResolvedSelection } from "@/lib/api/backend";
import type { PendingSelection } from "@/lib/chat/scope";
import { createLocalUploadViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import type { PdfSelectionChange } from "@/sections/pdf-viewer/adapter/types";
import { SELECTION_PREVIEW_HIGHLIGHT_OWNER } from "@/sections/pdf-viewer/highlights/transient-highlights";
import {
  createSelectionResolutionController,
  type SelectionResolutionBackendPort,
  type SelectionResolutionContext,
  type SelectionResolutionReport,
} from "./selection-resolution-controller";

const formattedSelection = [
  {
    pageIndex: 0,
    rect: {
      origin: { x: 1, y: 2 },
      size: { height: 20, width: 10 },
    },
    segmentRects: [],
  },
];

function createDeferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function resolvedSelection(
  overrides: Partial<ResolvedSelection> = {},
): ResolvedSelection {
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
  } as ResolvedSelection;
}

function selectionChange({
  documentId = "viewer-doc",
  hasSelection = true,
  onReaderRead = () => undefined,
  selectedText = Promise.resolve(["Raw PDF text"]),
}: {
  documentId?: string;
  hasSelection?: boolean;
  onReaderRead?: () => void;
  selectedText?: Promise<string[]>;
} = {}): PdfSelectionChange {
  return {
    documentId,
    hasSelection,
    reader: hasSelection
      ? {
          getFormattedSelection: () => {
            onReaderRead();
            return formattedSelection;
          },
          getSelectedText: () => {
            onReaderRead();
            return selectedText;
          },
        }
      : null,
  };
}

type BackendCall = Parameters<SelectionResolutionBackendPort>[0];

function createHarness({
  backendDocumentIds = { "viewer-doc": "backend-doc" },
  highlightResult = true,
  onHighlight = () => undefined,
  resolveSelection = async () => resolvedSelection(),
}: {
  backendDocumentIds?: Record<string, string>;
  highlightResult?: boolean;
  onHighlight?: (viewerDocumentId: string) => void;
  resolveSelection?: SelectionResolutionBackendPort;
} = {}) {
  let apiUrl = "http://api.test";
  let currentBackendDocumentIds = backendDocumentIds;
  let openDocumentIds = Object.keys(backendDocumentIds);
  let getViewerStateError: unknown = null;
  const clearedDocuments: string[] = [];
  const clearedPendingIdentities: Array<{
    backendDocumentId: string | null;
    viewerDocumentId: string;
  }> = [];
  const events: string[] = [];
  const highlightedDocuments: string[] = [];
  const published: PendingSelection[] = [];
  const reports: SelectionResolutionReport[] = [];

  let viewerIdentity = {
    backendDocumentIdForViewerId: (viewerDocumentId: string) =>
      currentBackendDocumentIds[viewerDocumentId] ?? null,
    openViewerDocumentIdForBackendId: (backendDocumentId: string) =>
      openDocumentIds.find(
        (viewerDocumentId) =>
          currentBackendDocumentIds[viewerDocumentId] === backendDocumentId,
      ) ?? null,
  };
  const stablePorts = {
    clearTransientHighlightOwner: (viewerDocumentId: string) => {
      clearedDocuments.push(viewerDocumentId);
      events.push(`clear:${viewerDocumentId}`);
      return true;
    },
    clearPendingSelectionForDocument: (identity: {
      backendDocumentId: string | null;
      viewerDocumentId: string;
    }) => {
      clearedPendingIdentities.push(identity);
      events.push(`clear-pending:${identity.viewerDocumentId}`);
    },
    getViewerState: () => {
      if (getViewerStateError) {
        throw getViewerStateError;
      }
      const documents = Object.fromEntries(
        Object.keys(currentBackendDocumentIds).map((viewerDocumentId) => [
          viewerDocumentId,
          createLocalUploadViewerDocumentSnapshot({
            error: null,
            name: `${viewerDocumentId}.pdf`,
            status: "loaded",
            viewerId: viewerDocumentId,
          }),
        ]),
      );
      return {
        activeDocumentId: openDocumentIds[0] ?? null,
        documents,
        openDocumentIds,
      };
    },
    replaceTransientHighlightOwner: (viewerDocumentId: string) => {
      onHighlight(viewerDocumentId);
      highlightedDocuments.push(viewerDocumentId);
      events.push(`highlight:${viewerDocumentId}`);
      return highlightResult
        ? ({ status: "applied" } as const)
        : ({ status: "failed" } as const);
    },
    publishPendingSelection: (selection: PendingSelection) => {
      published.push(selection);
      events.push(`publish:${selection.text}`);
    },
  };
  const makeContext = (): SelectionResolutionContext => ({
    apiUrl,
    ...stablePorts,
    selectionHighlightOwnerKey: SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    viewerIdentity,
  });
  const controller = createSelectionResolutionController({
    context: makeContext(),
    report: (event) => {
      reports.push(event);
      events.push(`report:${event.type}`);
    },
    resolveSelection,
  });

  return {
    clearedDocuments,
    clearedPendingIdentities,
    closeDocument: (viewerDocumentId: string) => {
      openDocumentIds = openDocumentIds.filter(
        (documentId) => documentId !== viewerDocumentId,
      );
    },
    controller,
    events,
    highlightedDocuments,
    published,
    reconcileApiUrl: (nextApiUrl: string) => {
      apiUrl = nextApiUrl;
      controller.reconcileContext(makeContext());
    },
    reconcileViewerIdentity: () => {
      viewerIdentity = { ...viewerIdentity };
      controller.reconcileContext(makeContext());
    },
    reports,
    setBackendDocumentIds: (nextIds: Record<string, string>) => {
      currentBackendDocumentIds = nextIds;
    },
    setGetViewerStateError: (error: unknown) => {
      getViewerStateError = error;
    },
  };
}

test("latest selection retires and aborts the previous backend attempt", async () => {
  const first = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return calls.length === 1
        ? first.promise
        : Promise.resolve(resolvedSelection({ text: "Latest result" }));
    },
  });

  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();
  await harness.controller.handleSelectionChange(
    selectionChange({ selectedText: Promise.resolve(["Latest raw text"]) }),
  );

  assert.equal(calls.length, 2);
  assert.equal(calls[0]?.signal.aborted, true);
  assert.equal(harness.published.at(-1)?.text, "Latest result");

  first.resolve(resolvedSelection({ text: "Stale result" }));
  await stale;
  assert.equal(harness.published.at(-1)?.text, "Latest result");
  assert.deepEqual(harness.reports, []);
});

test("stale reader success and failure have no effects", async () => {
  const staleSuccessReader = createDeferred<string[]>();
  const backendCalls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: async (call) => {
      backendCalls.push(call);
      return resolvedSelection();
    },
  });

  const staleSuccess = harness.controller.handleSelectionChange(
    selectionChange({ selectedText: staleSuccessReader.promise }),
  );
  await harness.controller.handleSelectionChange(selectionChange());
  const eventCountAfterCurrentSuccess = harness.events.length;
  staleSuccessReader.resolve(["Stale reader text"]);
  await staleSuccess;
  assert.equal(harness.events.length, eventCountAfterCurrentSuccess);

  const staleFailureReader = createDeferred<string[]>();
  const staleFailure = harness.controller.handleSelectionChange(
    selectionChange({ selectedText: staleFailureReader.promise }),
  );
  await harness.controller.handleSelectionChange(selectionChange());
  const eventCountAfterReplacement = harness.events.length;
  staleFailureReader.reject(new Error("stale capture failed"));
  await staleFailure;

  assert.equal(backendCalls.length, 2);
  assert.equal(harness.events.length, eventCountAfterReplacement);
  assert.equal(harness.published.length, 2);
  assert.deepEqual(harness.reports, []);
});

test("stale backend failure is silent", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const harness = createHarness({ resolveSelection: () => backend.promise });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();

  await harness.controller.handleSelectionChange(
    selectionChange({ hasSelection: false }),
  );
  backend.reject(new Error("stale failure"));
  await stale;

  assert.deepEqual(harness.published, []);
  assert.deepEqual(harness.reports, []);
});

test("API replacement retires active work and suppresses stale completion", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return backend.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();

  harness.reconcileApiUrl("http://next-api.test");
  assert.equal(calls[0]?.signal.aborted, true);
  backend.resolve(resolvedSelection());
  await stale;

  assert.deepEqual(harness.published, []);
  assert.deepEqual(harness.reports, []);
});

test("viewer identity replacement retires active work", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return backend.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();

  harness.reconcileViewerIdentity();
  assert.equal(calls[0]?.signal.aborted, true);
  backend.resolve(resolvedSelection());
  await stale;

  assert.deepEqual(harness.published, []);
});

test("document reconciliation retires only work for a closed selection document", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    backendDocumentIds: {
      "other-viewer-doc": "other-backend-doc",
      "viewer-doc": "backend-doc",
    },
    resolveSelection: (call) => {
      calls.push(call);
      return backend.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();

  harness.closeDocument("other-viewer-doc");
  harness.controller.reconcileOpenDocuments();
  assert.equal(calls[0]?.signal.aborted, false);

  harness.closeDocument("viewer-doc");
  harness.controller.reconcileOpenDocuments();
  assert.equal(calls[0]?.signal.aborted, true);
  backend.resolve(resolvedSelection());
  await stale;
  assert.deepEqual(harness.published, []);
});

test("selection loss on an unrelated document preserves active work", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const harness = createHarness({
    backendDocumentIds: {
      "other-viewer-doc": "other-backend-doc",
      "viewer-doc": "backend-doc",
    },
    resolveSelection: () => backend.promise,
  });
  const active = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();

  await harness.controller.handleSelectionChange(
    selectionChange({ documentId: "other-viewer-doc", hasSelection: false }),
  );
  backend.resolve(resolvedSelection());
  await active;

  assert.equal(harness.published.at(-1)?.text, "Resolved markdown");
  assert.deepEqual(harness.clearedDocuments, [
    "other-viewer-doc",
    "viewer-doc",
  ]);
});

test("local-only selection bypasses the backend and publishes raw data", async () => {
  let backendCalls = 0;
  const harness = createHarness({
    backendDocumentIds: { "viewer-local": "" },
    resolveSelection: async () => {
      backendCalls += 1;
      return resolvedSelection();
    },
  });
  harness.setBackendDocumentIds({});

  await harness.controller.handleSelectionChange(
    selectionChange({ documentId: "viewer-local" }),
  );

  assert.equal(backendCalls, 0);
  assert.deepEqual(harness.published.at(-1)?.identity, {
    type: "viewer",
    viewerDocumentId: "viewer-local",
  });
  assert.equal(harness.published.at(-1)?.text, "Raw PDF text");
});

test("current backend failure publishes fallback before reporting", async () => {
  const failure = new Error("backend unavailable");
  const harness = createHarness({
    resolveSelection: async () => {
      throw failure;
    },
  });

  await harness.controller.handleSelectionChange(selectionChange());

  assert.equal(harness.published.at(-1)?.text, "Raw PDF text");
  assert.equal(harness.reports[0]?.type, "resolution-failed");
  assert.deepEqual(harness.events.slice(-3), [
    "clear:viewer-doc",
    "publish:Raw PDF text",
    "report:resolution-failed",
  ]);
});

test("current resolved-selection validation failure publishes fallback", async () => {
  const harness = createHarness({
    resolveSelection: async () =>
      resolvedSelection({
        resolved_pages: [
          {
            page_index: 1,
            rects: [{ x0: 4, x1: 4, y0: 5, y1: 7 }],
          },
        ],
      }),
  });

  await harness.controller.handleSelectionChange(selectionChange());

  assert.equal(harness.published.at(-1)?.text, "Raw PDF text");
  assert.equal(harness.reports.at(-1)?.type, "resolution-failed");
});

test("resolved expansion highlights are applied before publication", async () => {
  const harness = createHarness({
    resolveSelection: async () =>
      resolvedSelection({
        line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
        selection_expansion: {
          expanded_offsets: { end: 20, start: 0 },
          expanded_statement_indices: [1],
          original_offsets: { end: 10, start: 0 },
          threshold: 0.5,
        },
      }),
  });

  await harness.controller.handleSelectionChange(selectionChange());

  assert.deepEqual(harness.events.slice(-2), [
    "highlight:viewer-doc",
    "publish:Resolved markdown",
  ]);
});

test("replacement started while highlighting prevents stale publication and reporting", async () => {
  let backendCalls = 0;
  let replacement: Promise<void> | null = null;
  const harness = createHarness({
    onHighlight: () => {
      replacement = harness.controller.handleSelectionChange(
        selectionChange({
          selectedText: Promise.resolve(["Replacement raw text"]),
        }),
      );
    },
    resolveSelection: async () => {
      backendCalls += 1;
      return backendCalls === 1
        ? resolvedSelection({
            line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
            selection_expansion: {
              expanded_offsets: { end: 20, start: 0 },
              expanded_statement_indices: [1],
              original_offsets: { end: 10, start: 0 },
              threshold: 0.5,
            },
          })
        : resolvedSelection({ text: "Replacement result" });
    },
  });

  await harness.controller.handleSelectionChange(selectionChange());
  await replacement;

  assert.equal(backendCalls, 2);
  assert.deepEqual(
    harness.published.map((selection) => selection.text),
    ["Replacement result"],
  );
  assert.deepEqual(harness.reports, []);
});

test("unavailable expansion highlights preserve resolved context and report", async () => {
  const harness = createHarness({
    highlightResult: false,
    resolveSelection: async () =>
      resolvedSelection({
        line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
        selection_expansion: {
          expanded_offsets: { end: 20, start: 0 },
          expanded_statement_indices: [1],
          original_offsets: { end: 10, start: 0 },
          threshold: 0.5,
        },
      }),
  });

  await harness.controller.handleSelectionChange(selectionChange());

  assert.equal(harness.published.at(-1)?.text, "Resolved markdown");
  assert.equal(harness.reports.at(-1)?.type, "annotations-unavailable");
});

test("throwing expansion highlight preserves resolved context and reports", async () => {
  const harness = createHarness({
    resolveSelection: async () =>
      resolvedSelection({
        line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
        selection_expansion: {
          expanded_offsets: { end: 20, start: 0 },
          expanded_statement_indices: [1],
          original_offsets: { end: 10, start: 0 },
          threshold: 0.5,
        },
      }),
  });
  const published: PendingSelection[] = [];
  const throwingContext = {
    apiUrl: "http://api.test",
    clearTransientHighlightOwner: () => true,
    clearPendingSelectionForDocument: () => undefined,
    getViewerState: () => ({
      activeDocumentId: "viewer-doc",
      documents: {
        "viewer-doc": createLocalUploadViewerDocumentSnapshot({
          error: null,
          name: "viewer-doc.pdf",
          status: "loaded",
          viewerId: "viewer-doc",
        }),
      },
      openDocumentIds: ["viewer-doc"],
    }),
    replaceTransientHighlightOwner: () => {
      throw new Error("annotations initializing");
    },
    publishPendingSelection: (selection: PendingSelection) =>
      published.push(selection),
    selectionHighlightOwnerKey: SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    viewerIdentity: {
      backendDocumentIdForViewerId: () => "backend-doc",
      openViewerDocumentIdForBackendId: () => "viewer-doc",
    },
  } satisfies SelectionResolutionContext;
  harness.controller.reconcileContext(throwingContext);

  await harness.controller.handleSelectionChange(selectionChange());

  assert.equal(published.at(-1)?.text, "Resolved markdown");
  assert.equal(harness.reports.at(-1)?.type, "annotations-unavailable");
});

test("replacement retires the old attempt before firing its abort event", async (t) => {
  const NativeAbortController = globalThis.AbortController;
  const controllers: AbortController[] = [];
  class TrackingAbortController extends NativeAbortController {
    constructor() {
      super();
      controllers.push(this);
    }
  }
  globalThis.AbortController = TrackingAbortController;
  t.after(() => {
    globalThis.AbortController = NativeAbortController;
  });

  const first = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return calls.length === 1
        ? first.promise
        : Promise.resolve(resolvedSelection({ text: "replacement" }));
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();
  let abortDispatched = false;
  let listenerAttempt: Promise<void> | null = null;
  calls[0]?.signal.addEventListener("abort", () => {
    abortDispatched = true;
    listenerAttempt = harness.controller.handleSelectionChange(
      selectionChange({ selectedText: Promise.resolve(["listener"]) }),
    );
  });

  await harness.controller.handleSelectionChange(selectionChange());
  await listenerAttempt;
  first.resolve(resolvedSelection({ text: "stale" }));
  await stale;

  assert.equal(abortDispatched, true);
  assert.equal(controllers.length, 3);
  assert.equal(controllers[1]?.signal.aborted, true);
  assert.equal(harness.published.at(-1)?.text, "replacement");
});

test("abort-listener disposal prevents replacement capture and backend work", async () => {
  const first = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return first.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();
  calls[0]?.signal.addEventListener("abort", () => {
    harness.controller.dispose();
  });
  let replacementReaderCalls = 0;

  await harness.controller.handleSelectionChange(
    selectionChange({
      onReaderRead: () => {
        replacementReaderCalls += 1;
      },
    }),
  );

  assert.equal(replacementReaderCalls, 0);
  assert.equal(calls.length, 1);
  assert.deepEqual(harness.events, []);

  first.resolve(resolvedSelection({ text: "stale" }));
  await stale;
  assert.deepEqual(harness.events, []);
});

test("abort-listener context reconciliation prevents stale-context replacement work", async () => {
  const first = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return first.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();
  calls[0]?.signal.addEventListener("abort", () => {
    harness.reconcileApiUrl("http://next-api.test");
  });
  let replacementReaderCalls = 0;

  await harness.controller.handleSelectionChange(
    selectionChange({
      onReaderRead: () => {
        replacementReaderCalls += 1;
      },
    }),
  );

  assert.equal(replacementReaderCalls, 0);
  assert.equal(calls.length, 1);
  assert.deepEqual(harness.events, []);

  first.resolve(resolvedSelection({ text: "stale" }));
  await stale;
  assert.deepEqual(harness.events, []);
});

test("selection loss does not clear artifacts when its abort listener disposes the controller", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return backend.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();
  calls[0]?.signal.addEventListener("abort", () => {
    harness.controller.dispose();
  });

  await harness.controller.handleSelectionChange(
    selectionChange({ hasSelection: false }),
  );

  assert.deepEqual(harness.events, []);
  backend.resolve(resolvedSelection());
  await stale;
  assert.deepEqual(harness.events, []);
});

test("selection loss does not clear artifacts through a context changed by its abort listener", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return backend.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();
  calls[0]?.signal.addEventListener("abort", () => {
    harness.reconcileApiUrl("http://next-api.test");
  });

  await harness.controller.handleSelectionChange(
    selectionChange({ hasSelection: false }),
  );

  assert.deepEqual(harness.events, []);
  backend.resolve(resolvedSelection());
  await stale;
  assert.deepEqual(harness.events, []);
});

test("dispose aborts active work and makes stale completion silent", async () => {
  const backend = createDeferred<ResolvedSelection>();
  const calls: BackendCall[] = [];
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return backend.promise;
    },
  });
  const stale = harness.controller.handleSelectionChange(selectionChange());
  await Promise.resolve();

  harness.controller.dispose();
  assert.equal(calls[0]?.signal.aborted, true);
  backend.reject(new Error("disposed"));
  await stale;

  assert.deepEqual(harness.published, []);
  assert.deepEqual(harness.reports, []);
  await harness.controller.handleSelectionChange(selectionChange());
  assert.equal(calls.length, 1);
});

test("unexpected post-capture failures propagate", async () => {
  const harness = createHarness();
  const failure = new Error("viewer store invariant failed");
  harness.setGetViewerStateError(failure);

  await assert.rejects(
    harness.controller.handleSelectionChange(selectionChange()),
    failure,
  );
  assert.deepEqual(harness.reports, []);
});
