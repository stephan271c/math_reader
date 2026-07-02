import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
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
import {
  createRef,
  createViewerIdentityTestResolver,
} from "@/sections/pdf-viewer/test-utils";
import type {
  PdfFormattedSelection,
  PdfSelectionChange,
  PdfSelectionReader,
} from "@/sections/pdf-viewer/adapter/types";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { useSelectionResolution } from "./use-selection-resolution";

type SelectionControls = ReturnType<typeof useSelectionResolution>;

export type FetchCall = {
  bodyText: string;
  method: string;
  signal: AbortSignal;
  url: string;
};

export type HighlightEvent =
  | { target: ClearDocumentHighlightsTarget; type: "clear" }
  | {
      documentId: string;
      regions: DrawableHighlightRegion[];
      type: "highlight";
    };

export const rawSelectionPages = [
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

export const existingPendingSelection: PendingSelection =
  createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc",
      viewerDocumentId: "viewer-doc",
    },
    document_title: "Active Paper.pdf",
    pages: rawSelectionPages,
    text: "Existing selection",
  });

export const unrelatedPendingSelection: PendingSelection =
  createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: "other-backend-doc",
      viewerDocumentId: "other-viewer-doc",
    },
    document_title: "Other Paper.pdf",
    pages: rawSelectionPages,
    text: "Other selection",
  });

export function createDeferred<T>(): {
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

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    headers: { "content-type": "application/json" },
    status,
  });
}

export function lastToast(): ToastT {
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

export function installSelectionResolveFetch(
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

export async function waitFor(assertion: () => void): Promise<void> {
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

export function resolvedSelectionResponse(
  overrides: Record<string, unknown> = {},
) {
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

export function createSelectionReader({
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

export function selectionChange({
  documentId = "viewer-doc",
  hasSelection = true,
  reader = createSelectionReader(),
}: Partial<PdfSelectionChange> = {}): PdfSelectionChange {
  return { documentId, hasSelection, reader };
}

export function syncedLocalDocument(options: {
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

function cloneHighlightRegion(
  region: DrawableHighlightRegion,
): DrawableHighlightRegion {
  return {
    ...region,
    bbox_2d: [...region.bbox_2d],
  };
}

function cloneHighlightRegions(
  regions: DrawableHighlightRegion[],
): DrawableHighlightRegion[] {
  return regions.map(cloneHighlightRegion);
}

function createSelectionTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

export function createSelectionHarness({
  apiUrl = "http://api.test",
  highlightOpenDocumentRegionsError = null,
  highlightOpenDocumentRegionsResult = true,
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
  highlightOpenDocumentRegionsError?: unknown;
  highlightOpenDocumentRegionsResult?: boolean;
  initialPendingSelection?: PendingSelection | null;
  localUploadBackendDocumentIds?: Record<string, string>;
  openDocumentIds?: string[];
  viewerDocuments?: ViewerState["documents"];
} = {}): {
  controls: SelectionControls;
  getVisibleHighlights: (viewerDocumentId: string) => DrawableHighlightRegion[];
  getPendingSelection: () => PendingSelection | null;
  highlightEvents: HighlightEvent[];
  rerender: (options?: {
    apiUrl?: string;
    localUploadBackendDocumentIds?: Record<string, string>;
    openDocumentIds?: string[];
    viewerDocuments?: ViewerState["documents"];
  }) => void;
  seedVisibleHighlights: (
    documentId: string,
    regions?: DrawableHighlightRegion[],
  ) => void;
  unmount: () => void;
} {
  let pendingSelection = initialPendingSelection;
  let seededPendingSelection = false;
  let currentApiUrl = apiUrl;
  const highlightEvents: HighlightEvent[] = [];
  const viewerDocumentsRef = createRef(viewerDocuments);
  let currentLocalUploadBackendDocumentIds = localUploadBackendDocumentIds;
  let currentOpenDocumentIds = openDocumentIds ?? Object.keys(viewerDocuments);
  let controls: SelectionControls | null = null;
  const queryClient = createSelectionTestQueryClient();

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
        return true;
      },
      highlightOpenDocumentRegions: (documentId, regions) => {
        if (highlightOpenDocumentRegionsError) {
          highlightEvents.push({
            documentId,
            regions: cloneHighlightRegions(regions),
            type: "highlight",
          });
          throw highlightOpenDocumentRegionsError;
        }
        if (!highlightOpenDocumentRegionsResult) {
          highlightEvents.push({
            documentId,
            regions: cloneHighlightRegions(regions),
            type: "highlight",
          });
          highlightEvents.push({
            target: { type: "viewer", viewerDocumentId: documentId },
            type: "clear",
          });
          return false;
        }
        highlightEvents.push({
          documentId,
          regions: cloneHighlightRegions(regions),
          type: "highlight",
        });
        return true;
      },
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
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () =>
          currentLocalUploadBackendDocumentIds,
        getViewerState: () => ({
          activeDocumentId: currentOpenDocumentIds[0] ?? null,
          openDocumentIds: currentOpenDocumentIds,
          documents: viewerDocumentsRef.current,
        }),
      }),
    });
    return null;
  }

  const renderResult = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(SelectionProvider, null, createElement(Harness)),
    ),
  );
  assert.ok(controls);

  return {
    controls,
    getVisibleHighlights: (viewerDocumentId) => {
      const visibleHighlightsByViewerDocumentId = new Map<
        string,
        DrawableHighlightRegion[]
      >();

      for (const event of highlightEvents) {
        if (event.type === "highlight") {
          visibleHighlightsByViewerDocumentId.set(
            event.documentId,
            cloneHighlightRegions(event.regions),
          );
          continue;
        }

        if (event.target.type === "all") {
          visibleHighlightsByViewerDocumentId.clear();
          continue;
        }

        if (event.target.type === "viewer") {
          visibleHighlightsByViewerDocumentId.delete(
            event.target.viewerDocumentId,
          );
          continue;
        }

        for (const [viewerId, backendId] of Object.entries(
          currentLocalUploadBackendDocumentIds,
        )) {
          if (backendId === event.target.backendDocumentId) {
            visibleHighlightsByViewerDocumentId.delete(viewerId);
          }
        }
      }

      return (
        visibleHighlightsByViewerDocumentId
          .get(viewerDocumentId)
          ?.map(cloneHighlightRegion) ?? []
      );
    },
    getPendingSelection: () => pendingSelection,
    highlightEvents,
    rerender: (options = {}) => {
      currentApiUrl = options.apiUrl ?? currentApiUrl;
      if (options.viewerDocuments) {
        viewerDocumentsRef.current = options.viewerDocuments;
      }
      if (options.localUploadBackendDocumentIds) {
        currentLocalUploadBackendDocumentIds =
          options.localUploadBackendDocumentIds;
      }
      currentOpenDocumentIds =
        options.openDocumentIds ?? currentOpenDocumentIds;
      act(() => {
        renderResult.rerender(
          createElement(
            QueryClientProvider,
            { client: queryClient },
            createElement(SelectionProvider, null, createElement(Harness)),
          ),
        );
      });
      assert.ok(controls);
    },
    seedVisibleHighlights: (
      documentId,
      regions = [{ bbox_2d: [101, 102, 103, 104], page_index: 0 }],
    ) => {
      highlightEvents.push({
        documentId,
        regions: cloneHighlightRegions(regions),
        type: "highlight",
      });
    },
    unmount: () => {
      act(() => {
        renderResult.unmount();
      });
      queryClient.clear();
    },
  };
}
