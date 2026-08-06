import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, createRef, StrictMode } from "react";
import { act, render } from "@testing-library/react";

import type { PdfSelectionEvent } from "@/sections/pdf-viewer/adapter/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  createPendingSelection,
  reidentifyPendingSelection,
} from "@/lib/chat/scope";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import type { PendingSelectionEntry } from "@/providers/selection";
import { pendingSelectionHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import type { ActiveThreadSelectionHandoff } from "./pdf-viewer-selection-context";
import type {
  SelectionResolutionContext,
  SelectionResolutionController,
  ViewerSelectionDraft,
} from "./selection-resolution-controller";
import {
  createHarness,
  endEvent,
} from "./selection-resolution-controller-test-support";
import {
  acknowledgeActiveThreadSelectionHandoffRegions,
  PdfViewerSelectionControllerRuntime,
  selectionHandoffMatchesVisibleScope,
  settleActiveThreadSelectionHandoff,
} from "./pdf-viewer-selection-runtime";

const viewerState = {
  activeDocumentId: "backend-doc",
  documents: {
    "backend-doc": {
      error: null,
      id: "backend-doc",
      name: "backend-doc.pdf",
      source: "project" as const,
      status: "loaded" as const,
    },
  },
  openDocumentIds: ["backend-doc"],
};

function pendingSelectionEntry(
  id: string,
  highlightRegions: DrawableHighlightRegion[],
): PendingSelectionEntry {
  const viewerDocumentId = `viewer-${id}`;
  const backendDocumentId = `backend-${id}`;
  const rawSelection = createPendingSelection({
    identity: { type: "viewer", viewerDocumentId },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: id,
  });
  return {
    backendDocumentId,
    highlightOwner: pendingSelectionHighlightOwnerKey(id),
    highlightRegions,
    id,
    rawSelection,
    selection: reidentifyPendingSelection(rawSelection, {
      backendDocumentId,
      type: "backend",
      viewerDocumentId,
    }),
    status: "ready",
    viewerDocumentId,
  } satisfies PendingSelectionEntry;
}

test("handoff acknowledgement removes only proven regions and retires the complete copy", () => {
  const regionA: DrawableHighlightRegion = {
    page_index: 1,
    bbox_2d: [1, 2, 3, 4],
  };
  const regionB: DrawableHighlightRegion = {
    page_index: 12,
    bbox_2d: [5, 6, 7, 8],
  };
  const handoff = {
    apiUrl: "http://api.test",
    entries: [
      pendingSelectionEntry("entry-a", [regionA, regionB]),
      pendingSelectionEntry("entry-b", [regionB]),
    ],
    localThreadId: "local-thread",
    projectId: "project-1",
    revision: 3,
    submissionId: "submission-1",
    threadId: canonicalThreadId("thread-1"),
  } satisfies ActiveThreadSelectionHandoff;

  assert.equal(
    acknowledgeActiveThreadSelectionHandoffRegions(handoff, 3, []),
    handoff,
  );
  const partial = acknowledgeActiveThreadSelectionHandoffRegions(handoff, 3, [
    { entryId: "entry-a", regions: [regionA] },
  ]);
  assert.deepEqual(
    partial?.entries.map((entry) => [entry.id, entry.highlightRegions]),
    [
      ["entry-a", [regionB]],
      ["entry-b", [regionB]],
    ],
  );
  assert.equal(
    acknowledgeActiveThreadSelectionHandoffRegions(partial, 3, [
      { entryId: "entry-a", regions: [regionB] },
      { entryId: "entry-b", regions: [regionB] },
    ]),
    null,
  );
});

test("submission settlement consumes only an admitted exact handoff", () => {
  const handoff = {
    apiUrl: "http://api.test",
    entries: [pendingSelectionEntry("captured-entry", [])],
    localThreadId: "local-thread",
    projectId: "project-1",
    revision: 2,
    submissionId: "submission-1",
    threadId: canonicalThreadId("thread-1"),
  } satisfies ActiveThreadSelectionHandoff;
  const rejection = {
    apiUrl: "http://api.test",
    outcome: "rejected" as const,
    projectId: "project-1",
    submissionId: "submission-1",
    threadId: handoff.threadId,
  };
  const removals: string[][] = [];
  const removePendingEntries = (entries: readonly Readonly<{ id: string }>[]) =>
    removals.push(entries.map(({ id }) => id));

  assert.equal(
    settleActiveThreadSelectionHandoff(
      handoff,
      {
        ...rejection,
        submissionId: "later-submission",
      },
      removePendingEntries,
    ),
    handoff,
  );
  assert.deepEqual(removals, []);

  assert.equal(
    settleActiveThreadSelectionHandoff(
      handoff,
      { ...rejection, outcome: "admitted" },
      removePendingEntries,
    ),
    handoff,
  );
  assert.deepEqual(removals, [["captured-entry"]]);

  assert.equal(
    settleActiveThreadSelectionHandoff(
      handoff,
      rejection,
      removePendingEntries,
    ),
    null,
  );
  assert.deepEqual(removals, [["captured-entry"]]);
});

test("retirement preserves the captured highlight owner while admission removes only that entry once", async () => {
  const harness = createHarness();
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1, "A raw"));
  await harness.waitForDraftSettlement(1);
  const admittedA = harness.controller.addDraftToContext(1);
  assert.ok(admittedA?.ok);
  if (!admittedA?.ok) assert.fail("Expected selection A admission");
  await harness.waitForAttemptSettlement(admittedA.entry.id);

  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 2, "B raw"));
  await harness.waitForDraftSettlement(2);
  const admittedB = harness.controller.addDraftToContext(2);
  assert.ok(admittedB?.ok);
  if (!admittedB?.ok) assert.fail("Expected selection B admission");
  await harness.waitForAttemptSettlement(admittedB.entry.id);

  const handoff = {
    apiUrl: "http://api.test",
    entries: [harness.entries[0]!],
    localThreadId: "local-thread",
    projectId: "project-1",
    revision: 1,
    submissionId: "submission-1",
    threadId: canonicalThreadId("thread-1"),
  } satisfies ActiveThreadSelectionHandoff;
  const settlement = {
    apiUrl: handoff.apiUrl,
    outcome: "retired" as const,
    projectId: handoff.projectId,
    submissionId: handoff.submissionId,
    threadId: handoff.threadId,
  };
  const removePendingEntries = (
    entries: Parameters<SelectionResolutionController["removeEntries"]>[0],
  ) => harness.controller.removeEntries(entries);

  assert.equal(
    settleActiveThreadSelectionHandoff(
      handoff,
      settlement,
      removePendingEntries,
    ),
    null,
  );
  assert.deepEqual(
    harness.entries.map(({ id }) => id),
    [admittedA.entry.id, admittedB.entry.id],
  );
  assert.deepEqual(harness.installedHighlights, ["viewer-a", "viewer-b"]);
  assert.deepEqual(harness.clearedHighlights, []);

  assert.equal(
    settleActiveThreadSelectionHandoff(
      handoff,
      { ...settlement, outcome: "admitted" },
      removePendingEntries,
    ),
    handoff,
  );
  assert.deepEqual(
    harness.entries.map(({ id }) => id),
    [admittedB.entry.id],
  );
  assert.deepEqual(harness.clearedHighlights, ["viewer-a"]);

  settleActiveThreadSelectionHandoff(
    handoff,
    { ...settlement, outcome: "admitted" },
    removePendingEntries,
  );
  assert.deepEqual(
    harness.entries.map(({ id }) => id),
    [admittedB.entry.id],
  );
  assert.deepEqual(harness.clearedHighlights, ["viewer-a"]);
});

test("threadless handoff matching requires the initiating local draft", () => {
  const handoffScope = {
    apiUrl: "http://api.test",
    localThreadId: "local-a",
    projectId: "project-1",
    threadId: canonicalThreadId("thread-a"),
  } as const;

  assert.equal(
    selectionHandoffMatchesVisibleScope(
      { ...handoffScope, threadId: null },
      handoffScope,
    ),
    true,
  );
  assert.equal(
    selectionHandoffMatchesVisibleScope(
      { ...handoffScope, localThreadId: "local-b", threadId: null },
      handoffScope,
    ),
    false,
  );
  assert.equal(
    selectionHandoffMatchesVisibleScope(
      { ...handoffScope, localThreadId: "local-b" },
      handoffScope,
    ),
    true,
  );
  assert.equal(
    selectionHandoffMatchesVisibleScope(
      { ...handoffScope, threadId: canonicalThreadId("thread-b") },
      handoffScope,
    ),
    false,
  );
});

test("StrictMode replay leaves one live handler and selection end publishes only a draft", async () => {
  const handlers = new Set<(event: PdfSelectionEvent) => void>();
  const controllerRef = createRef<SelectionResolutionController | null>();
  const drafts: ViewerSelectionDraft[] = [];
  let reserveCount = 0;
  const selectionContext = {
    apiUrl: "http://api.test",
    projectId: "project-1",
    clearNativeSelection: () => true,
    clearTransientHighlightOwner: () => true,
    completePendingSelectionWithRawFallback: () => true,
    getViewerState: () => viewerState,
    publishViewerSelectionDraft: (value) => {
      if (value) drafts.push(value);
    },
    removeCapturedPendingSelections: () => [],
    replaceTransientHighlightOwner: () => ({ status: "applied" as const }),
    reservePendingSelection: () => {
      reserveCount += 1;
      return { ok: false as const, reason: "count-limit" as const };
    },
    resolvePendingSelection: () => "missing" as const,
    viewerIdentity: {
      backendDocumentIdForViewerId: () => "backend-doc",
      openViewerDocumentIdForBackendId: () => "backend-doc",
    },
  } satisfies SelectionResolutionContext;

  const view = render(
    createElement(
      StrictMode,
      null,
      createElement(PdfViewerSelectionControllerRuntime, {
        controllerRef,
        registerSelectionEventHandler: (handler) => {
          handlers.add(handler);
          return () => handlers.delete(handler);
        },
        selectionContext,
        viewerState,
      }),
    ),
  );
  assert.equal(handlers.size, 1);

  await act(async () => {
    handlers
      .values()
      .next()
      .value?.({
        documentId: "backend-doc",
        formattedSelection: [
          {
            pageIndex: 0,
            rect: { x: 1, y: 2, width: 10, height: 20 },
          },
        ],
        revision: 1,
        selectedText: Promise.resolve(["Selected text"]),
        type: "end",
      });
    await Promise.resolve();
  });

  assert.equal(drafts.at(-1)?.revision, 1);
  assert.equal(reserveCount, 0);
  view.unmount();
  assert.equal(handlers.size, 0);
});
