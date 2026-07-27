import type { ResolvedSelection } from "@/lib/api/backend";
import { reidentifyPendingSelection } from "@/lib/chat/scope";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type {
  PendingSelectionAdmissionResult,
  PendingSelectionEntry,
} from "@/providers/selection";
import type { PdfSelectionEvent } from "@/sections/pdf-viewer/adapter/types";
import { pendingSelectionHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import {
  createSelectionResolutionController,
  type SelectionResolutionBackendPort,
  type SelectionResolutionContext,
  type SelectionResolutionReport,
  type ViewerSelectionDraft,
} from "./selection-resolution-controller";

const formattedSelection = [
  {
    pageIndex: 0,
    rect: {
      origin: { x: 1, y: 2 },
      size: { height: 20, width: 10 },
    },
  },
];

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function resolvedSelection(
  documentId: string,
  text: string,
): ResolvedSelection {
  return {
    document_id: documentId,
    line_regions: [],
    matched_blocks_by_page: [],
    matched_page_indices: [0],
    raw_pdf_text: text,
    resolution_method: "selection_alignment",
    sentence_indices: [2],
    source_offsets: { end: 30, start: 10 },
    text,
    text_match_score: 0.95,
  } as ResolvedSelection;
}

function endEvent(
  documentId: string,
  revision: number,
  text: string | Promise<string[]> = `${documentId} raw`,
): PdfSelectionEvent {
  return {
    documentId,
    formattedSelection,
    revision,
    selectedText: typeof text === "string" ? Promise.resolve([text]) : text,
    type: "end",
  };
}

type BackendCall = Parameters<SelectionResolutionBackendPort>[0];

function createHarness({
  backendIds = { "viewer-a": "backend-a", "viewer-b": "backend-b" },
  clearHighlightOwner = () => true,
  clearNativeSelection = () => true,
  highlightStatus = "applied",
  resolveSelection = async ({ backendDocumentId }) =>
    resolvedSelection(backendDocumentId, `${backendDocumentId} resolved`),
}: {
  backendIds?: Record<string, string | null>;
  clearHighlightOwner?: (viewerDocumentId: string) => boolean;
  clearNativeSelection?: (viewerDocumentId: string) => boolean;
  highlightStatus?: "applied" | "failed";
  resolveSelection?: SelectionResolutionBackendPort;
} = {}) {
  let activeDocumentId = Object.keys(backendIds)[0] ?? null;
  let apiUrl = "http://api.test";
  let projectId = "project-1";
  let entries: PendingSelectionEntry[] = [];
  let rejectAdmission = false;
  let nextId = 0;
  let draft: ViewerSelectionDraft | null = null;
  const clearedNative: string[] = [];
  const clearedHighlights: string[] = [];
  const installedHighlights: string[] = [];
  const operations: string[] = [];
  const reports: SelectionResolutionReport[] = [];
  const settledAttempts = new Set<string>();
  const settledDrafts = new Set<number>();
  const attemptWaiters = new Map<string, Array<() => void>>();
  const draftWaiters = new Map<number, Array<() => void>>();

  const publishSettlement = <TKey extends string | number>(
    settled: Set<TKey>,
    waiters: Map<TKey, Array<() => void>>,
    key: TKey,
  ) => {
    settled.add(key);
    waiters.get(key)?.forEach((resolve) => resolve());
    waiters.delete(key);
  };

  const waitForSettlement = <TKey extends string | number>(
    settled: Set<TKey>,
    waiters: Map<TKey, Array<() => void>>,
    key: TKey,
  ): Promise<void> => {
    if (settled.has(key)) return Promise.resolve();
    return new Promise((resolve) => {
      waiters.set(key, [...(waiters.get(key) ?? []), resolve]);
    });
  };

  const getViewerState = (): ViewerState => ({
    activeDocumentId,
    documents: Object.fromEntries(
      Object.entries(backendIds).map(([viewerId, backendDocumentId]) => [
        viewerId,
        backendDocumentId === viewerId
          ? createProjectViewerDocumentSnapshot({
              error: null,
              id: viewerId,
              name: `${viewerId}.pdf`,
              status: "loaded",
            })
          : createLocalUploadViewerDocumentSnapshot({
              error: null,
              name: `${viewerId}.pdf`,
              status: "loaded",
              viewerId,
            }),
      ]),
    ),
    openDocumentIds: Object.keys(backendIds),
  });

  const makeContext = (): SelectionResolutionContext => ({
    apiUrl,
    projectId,
    clearNativeSelection: (viewerDocumentId) => {
      clearedNative.push(viewerDocumentId);
      operations.push("native-clear");
      return clearNativeSelection(viewerDocumentId);
    },
    clearTransientHighlightOwner: (viewerDocumentId) => {
      clearedHighlights.push(viewerDocumentId);
      return clearHighlightOwner(viewerDocumentId);
    },
    completePendingSelectionWithRawFallback: (id) => {
      const index = entries.findIndex((entry) => entry.id === id);
      const entry = entries[index];
      if (!entry) return false;
      const next = [...entries];
      next[index] = { ...entry, status: "ready" };
      entries = next;
      return true;
    },
    getViewerState,
    publishViewerSelectionDraft: (value) => {
      draft = value;
      if (!value) operations.push("hide-draft");
    },
    removeCapturedPendingSelections: (ids) => {
      const capturedIds = new Set(ids);
      const removed = entries.filter((entry) => capturedIds.has(entry.id));
      entries = entries.filter((entry) => !capturedIds.has(entry.id));
      return removed;
    },
    replaceTransientHighlightOwner: (viewerDocumentId) => {
      installedHighlights.push(viewerDocumentId);
      return { status: highlightStatus };
    },
    reservePendingSelection: ({
      backendDocumentId,
      rawSelection,
      highlightRegions,
    }): PendingSelectionAdmissionResult => {
      operations.push("reserve");
      if (rejectAdmission) {
        return { ok: false, reason: "count-limit" };
      }
      const id = `entry-${++nextId}`;
      const entry: PendingSelectionEntry = {
        backendDocumentId,
        highlightOwner: pendingSelectionHighlightOwnerKey(id),
        highlightRegions: [...highlightRegions],
        id,
        rawSelection,
        selection: reidentifyPendingSelection(rawSelection, {
          backendDocumentId,
          type: "backend",
          viewerDocumentId: rawSelection.identity.viewerDocumentId,
        }),
        status: "resolving",
        viewerDocumentId: rawSelection.identity.viewerDocumentId,
      };
      entries = [...entries, entry];
      return { entry, ok: true };
    },
    resolvePendingSelection: (id, input) => {
      const index = entries.findIndex((entry) => entry.id === id);
      const entry = entries[index];
      if (!entry) return "missing";
      const next = [...entries];
      next[index] = {
        ...entry,
        highlightRegions: [...input.highlightRegions],
        selection: input.selection,
        status: "ready",
      };
      entries = next;
      return "resolved";
    },
    viewerIdentity: {
      backendDocumentIdForViewerId: (viewerDocumentId) =>
        backendIds[viewerDocumentId] ?? null,
      openViewerDocumentIdForBackendId: (backendDocumentId) =>
        Object.keys(backendIds).find(
          (viewerDocumentId) =>
            backendIds[viewerDocumentId] === backendDocumentId,
        ) ?? null,
    },
  });

  const controller = createSelectionResolutionController({
    context: makeContext(),
    report: (event) => {
      if (event.type === "attempt-settled") {
        publishSettlement(settledAttempts, attemptWaiters, event.entryId);
        return;
      }
      if (event.type === "draft-settled") {
        publishSettlement(settledDrafts, draftWaiters, event.revision);
        return;
      }
      reports.push(event);
    },
    resolveSelection,
  });

  return {
    clearedHighlights,
    clearedNative,
    controller,
    get draft() {
      return draft;
    },
    get entries() {
      return entries;
    },
    installedHighlights,
    operations,
    reconcileScope(nextApiUrl: string, nextProjectId: string) {
      apiUrl = nextApiUrl;
      projectId = nextProjectId;
      controller.reconcileContext(makeContext());
    },
    reports,
    rejectNextAdmission() {
      rejectAdmission = true;
    },
    setActiveDocument(viewerDocumentId: string) {
      activeDocumentId = viewerDocumentId;
    },
    setBackendDocumentId(
      viewerDocumentId: string,
      backendDocumentId: string | null,
    ) {
      backendIds[viewerDocumentId] = backendDocumentId;
    },
    waitForAttemptSettlement(entryId: string) {
      return waitForSettlement(settledAttempts, attemptWaiters, entryId);
    },
    waitForDraftSettlement(revision: number) {
      return waitForSettlement(settledDrafts, draftWaiters, revision);
    },
  };
}

export {
  createHarness,
  deferred,
  endEvent,
  formattedSelection,
  resolvedSelection,
};
export type { BackendCall };
