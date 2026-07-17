import assert from "node:assert/strict";
import test from "node:test";

import type { ResolvedSelection } from "@/lib/api/backend";
import { reidentifyPendingSelection } from "@/lib/chat/scope";
import type { ViewerState } from "@/lib/pdf/viewer-state";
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

async function settle(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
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

  const getViewerState = (): ViewerState => ({
    activeDocumentId,
    documents: Object.fromEntries(
      Object.entries(backendIds).map(([viewerId, backendDocumentId]) => [
        viewerId,
        backendDocumentId
          ? {
              backendDocumentId,
              error: null,
              id: viewerId,
              name: `${viewerId}.pdf`,
              source: "project" as const,
              status: "loaded" as const,
            }
          : {
              error: null,
              id: viewerId,
              name: `${viewerId}.pdf`,
              source: "local-upload" as const,
              status: "loaded" as const,
            },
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
    report: (event) => reports.push(event),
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
  };
}

test("selection end creates only a live draft and one exact-revision click reserves once", async () => {
  const calls: BackendCall[] = [];
  const resolution = deferred<ResolvedSelection>();
  const harness = createHarness({
    resolveSelection: (call) => {
      calls.push(call);
      return resolution.promise;
    },
  });

  harness.controller.handleSelectionEvent(endEvent("viewer-a", 7));
  await settle();
  assert.equal(harness.entries.length, 0);
  assert.equal(harness.draft?.revision, 7);

  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 8, "stale"));
  await settle();
  assert.equal(harness.draft?.revision, 7);
  harness.setActiveDocument("viewer-a");

  const reserved = harness.controller.addDraftToContext(7);
  assert.equal(reserved?.ok, true);
  assert.equal(harness.controller.addDraftToContext(7), null);
  assert.equal(harness.entries.length, 1);
  assert.deepEqual(harness.clearedNative, ["viewer-a"]);
  assert.equal(harness.draft, null);
  assert.equal(calls.length, 1);

  resolution.resolve(resolvedSelection("backend-a", "resolved"));
  await settle();
  assert.equal(harness.entries[0]?.status, "ready");
});

test("unsynced local selections remain drafts and cannot reserve context", async () => {
  const harness = createHarness({ backendIds: { "local-viewer": null } });
  harness.controller.handleSelectionEvent(endEvent("local-viewer", 1));
  await settle();
  assert.equal(harness.draft?.backendDocumentId, null);
  assert.equal(harness.controller.addDraftToContext(1), null);
  assert.equal(harness.entries.length, 0);
});

test("draft eligibility follows the current viewer-to-backend mapping without replacing its capture", async () => {
  const harness = createHarness({ backendIds: { "viewer-a": null } });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 4));
  await settle();
  const rawSelection = harness.draft?.rawSelection;

  harness.setBackendDocumentId("viewer-a", "backend-a");
  harness.controller.reconcileOpenDocuments();

  assert.equal(harness.draft?.backendDocumentId, "backend-a");
  assert.equal(harness.draft?.revision, 4);
  assert.equal(harness.draft?.rawSelection, rawSelection);
  assert.equal(harness.controller.addDraftToContext(4)?.ok, true);
  assert.equal(harness.entries[0]?.backendDocumentId, "backend-a");
});

test("add revalidates a draft whose backend mapping was removed before reservation", async () => {
  const harness = createHarness();
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 5));
  await settle();

  harness.setBackendDocumentId("viewer-a", null);

  assert.equal(harness.controller.addDraftToContext(5), null);
  assert.equal(harness.draft?.backendDocumentId, null);
  assert.equal(harness.draft?.revision, 5);
  assert.equal(harness.entries.length, 0);
});

test("add consumes before native clear, hides afterward, and retains context when clear fails", async () => {
  const resolution = deferred<ResolvedSelection>();
  let reentrantAdd: PendingSelectionAdmissionResult | null | undefined;
  let addDuringClear: (() => PendingSelectionAdmissionResult | null) | null =
    null;
  const harness = createHarness({
    clearNativeSelection: () => {
      reentrantAdd = addDuringClear?.() ?? null;
      return false;
    },
    resolveSelection: (call) => {
      harness.operations.push("start-attempt");
      return resolution.promise;
    },
  });
  addDuringClear = () => harness.controller.addDraftToContext(6);
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 6));
  await settle();
  harness.operations.length = 0;

  assert.equal(harness.controller.addDraftToContext(6)?.ok, true);

  assert.equal(reentrantAdd, null);
  assert.deepEqual(harness.operations, [
    "reserve",
    "native-clear",
    "hide-draft",
    "start-attempt",
  ]);
  assert.equal(harness.entries.length, 1);
  assert.equal(harness.entries[0]?.status, "resolving");
  assert.equal(
    harness.reports.some((event) => event.type === "native-clear-failed"),
    true,
  );

  resolution.resolve(resolvedSelection("backend-a", "resolved"));
  await settle();
});

test("A then B keeps click order when independent resolutions settle B then A", async () => {
  const a = deferred<ResolvedSelection>();
  const b = deferred<ResolvedSelection>();
  const signals = new Map<string, AbortSignal>();
  const harness = createHarness({
    resolveSelection: ({ backendDocumentId, signal }) => {
      signals.set(backendDocumentId, signal);
      return backendDocumentId === "backend-a" ? a.promise : b.promise;
    },
  });

  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1, "A raw"));
  await settle();
  harness.controller.addDraftToContext(1);
  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 2, "B raw"));
  await settle();
  harness.controller.addDraftToContext(2);

  assert.deepEqual(
    harness.entries.map(({ backendDocumentId, status }) => ({
      backendDocumentId,
      status,
    })),
    [
      { backendDocumentId: "backend-a", status: "resolving" },
      { backendDocumentId: "backend-b", status: "resolving" },
    ],
  );
  assert.equal(signals.get("backend-a")?.aborted, false);
  assert.equal(signals.get("backend-b")?.aborted, false);

  b.resolve(resolvedSelection("backend-b", "B resolved"));
  await settle();
  a.resolve(resolvedSelection("backend-a", "A resolved"));
  await settle();
  assert.deepEqual(
    harness.entries.map(({ backendDocumentId, selection }) => ({
      backendDocumentId,
      text: selection.text,
    })),
    [
      { backendDocumentId: "backend-a", text: "A resolved" },
      { backendDocumentId: "backend-b", text: "B resolved" },
    ],
  );
});

test("clearing one resolving entry aborts and removes only that entry", async () => {
  const resolutions = [
    deferred<ResolvedSelection>(),
    deferred<ResolvedSelection>(),
  ];
  const signals: AbortSignal[] = [];
  const harness = createHarness({
    resolveSelection: ({ signal }) => {
      signals.push(signal);
      return resolutions[signals.length - 1]!.promise;
    },
  });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await settle();
  harness.controller.addDraftToContext(1);
  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 2));
  await settle();
  harness.controller.addDraftToContext(2);

  harness.controller.removeEntries([harness.entries[0]!]);
  assert.equal(signals[0]?.aborted, true);
  assert.equal(signals[1]?.aborted, false);
  assert.deepEqual(
    harness.entries.map(({ backendDocumentId }) => backendDocumentId),
    ["backend-b"],
  );
  assert.deepEqual(harness.clearedHighlights, ["viewer-a"]);

  resolutions[0]!.resolve(resolvedSelection("backend-a", "stale"));
  resolutions[1]!.resolve(resolvedSelection("backend-b", "B resolved"));
  await settle();
  assert.equal(harness.entries[0]?.selection.text, "B resolved");
});

test("resolution failure keeps raw text while highlight failure keeps resolved text", async () => {
  const backendError = new Error("offline");
  const fallbackHarness = createHarness({
    resolveSelection: async () => {
      throw backendError;
    },
  });
  fallbackHarness.controller.handleSelectionEvent(
    endEvent("viewer-a", 1, "raw fallback"),
  );
  await settle();
  fallbackHarness.controller.addDraftToContext(1);
  await settle();
  assert.equal(fallbackHarness.entries[0]?.status, "ready");
  assert.equal(fallbackHarness.entries[0]?.selection.text, "raw fallback");
  assert.equal(
    fallbackHarness.reports.some(
      (event) =>
        event.type === "resolution-failed" && event.error === backendError,
    ),
    true,
  );

  const highlightHarness = createHarness({ highlightStatus: "failed" });
  highlightHarness.controller.handleSelectionEvent(endEvent("viewer-a", 2));
  await settle();
  highlightHarness.controller.addDraftToContext(2);
  await settle();
  assert.equal(
    highlightHarness.entries[0]?.selection.text,
    "backend-a resolved",
  );
  assert.equal(
    highlightHarness.reports.some(
      (event) => event.type === "annotations-unavailable",
    ),
    true,
  );
});

test("scope reconciliation aborts an old attempt and makes its result inert", async () => {
  const resolution = deferred<ResolvedSelection>();
  let signal: AbortSignal | undefined;
  const harness = createHarness({
    resolveSelection: (call) => {
      signal = call.signal;
      return resolution.promise;
    },
  });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await settle();
  harness.controller.addDraftToContext(1);
  harness.reconcileScope("http://other-api.test", "project-2");
  assert.equal(signal?.aborted, true);

  resolution.resolve(resolvedSelection("backend-a", "stale resolved"));
  await settle();
  assert.deepEqual(harness.entries, []);
  assert.deepEqual(harness.clearedHighlights, ["viewer-a"]);
  assert.equal(harness.installedHighlights.length, 0);
});

test("active-document reconciliation clears only the live draft", async () => {
  const harness = createHarness();
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await settle();
  harness.controller.addDraftToContext(1);
  await settle();
  assert.equal(harness.entries[0]?.status, "ready");

  harness.controller.handleSelectionEvent(endEvent("viewer-a", 2, "new draft"));
  await settle();
  assert.equal(harness.draft?.revision, 2);
  harness.setActiveDocument("viewer-b");
  harness.controller.reconcileOpenDocuments();

  assert.equal(harness.draft, null);
  assert.deepEqual(
    harness.entries.map(({ id }) => id),
    ["entry-1"],
  );
  assert.deepEqual(harness.clearedHighlights, []);
});

test("runtime dispose retires owned resolving entries but preserves ready entries", async () => {
  const pendingA = deferred<ResolvedSelection>();
  let pendingASignal: AbortSignal | undefined;
  const harness = createHarness({
    resolveSelection: (call) => {
      if (call.backendDocumentId === "backend-a") {
        pendingASignal = call.signal;
        return pendingA.promise;
      }
      return Promise.resolve(
        resolvedSelection(call.backendDocumentId, "ready B"),
      );
    },
  });

  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 1));
  await settle();
  harness.controller.addDraftToContext(1);
  await settle();
  assert.equal(harness.entries[0]?.status, "ready");

  harness.setActiveDocument("viewer-a");
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 2));
  await settle();
  harness.controller.addDraftToContext(2);
  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 3, "draft B"));
  await settle();
  assert.equal(harness.draft?.revision, 3);

  harness.controller.dispose();
  assert.equal(pendingASignal?.aborted, true);
  assert.equal(harness.draft, null);
  assert.deepEqual(
    harness.entries.map(({ backendDocumentId, status }) => ({
      backendDocumentId,
      status,
    })),
    [{ backendDocumentId: "backend-b", status: "ready" }],
  );
  assert.deepEqual(harness.clearedHighlights, ["viewer-a"]);

  pendingA.resolve(resolvedSelection("backend-a", "stale A"));
  await settle();
  assert.equal(harness.entries.length, 1);
  assert.equal(harness.installedHighlights.length, 1);
});

test("rejected Add preserves the live draft and creates no phantom work", async () => {
  let resolutionCalls = 0;
  const pending = deferred<ResolvedSelection>();
  const harness = createHarness({
    resolveSelection: () => {
      resolutionCalls += 1;
      return pending.promise;
    },
  });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await settle();
  harness.controller.addDraftToContext(1);
  assert.equal(resolutionCalls, 1);

  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 2));
  await settle();
  harness.rejectNextAdmission();
  assert.deepEqual(harness.controller.addDraftToContext(2), {
    ok: false,
    reason: "count-limit",
  });

  assert.equal(harness.draft?.revision, 2);
  assert.equal(harness.entries.length, 1);
  assert.equal(resolutionCalls, 1);
  assert.deepEqual(harness.clearedNative, ["viewer-a"]);
  assert.deepEqual(harness.clearedHighlights, []);
});

test("unexpected proven-owner cleanup failure reports once while repeats are inert", async () => {
  const failure = new Error("annotation removal failed");
  const harness = createHarness({
    clearHighlightOwner: () => {
      throw failure;
    },
  });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await settle();
  harness.controller.addDraftToContext(1);
  await settle();
  const entryId = harness.entries[0]!.id;

  harness.controller.removeEntries([{ id: entryId }]);
  harness.controller.removeEntries([{ id: entryId }]);

  assert.deepEqual(harness.entries, []);
  assert.equal(harness.clearedHighlights.length, 1);
  assert.deepEqual(
    harness.reports.filter((event) => event.type === "owner-cleanup-failed"),
    [
      {
        backendDocumentId: "backend-a",
        entryId,
        error: failure,
        type: "owner-cleanup-failed",
      },
    ],
  );
});
