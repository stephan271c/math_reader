import test from "node:test";
import assert from "node:assert/strict";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import type { ActiveThreadSelectionHandoff } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER } from "./transient-highlights";
import {
  ActiveThreadApplyFailureReporter,
  ActiveThreadSelectionHighlightController,
  durableHandoffAcknowledgements,
  mergeActiveThreadHighlightRegions,
  projectActiveThreadSelectionHandoff,
  type ActiveThreadHighlightScope,
} from "./active-thread-selection-highlight-controller";

const regionA: DrawableHighlightRegion = {
  page_index: 2,
  bbox_2d: [1, 2, 3, 4],
};
const regionB: DrawableHighlightRegion = {
  page_index: 4,
  bbox_2d: [5, 6, 7, 8],
};

function scope(
  threadId: string,
  overrides: Partial<ActiveThreadHighlightScope> = {},
): ActiveThreadHighlightScope {
  return {
    apiUrl: "http://api.test",
    backendDocumentId: "backend-document-1",
    pageEnd: 8,
    pageStart: 0,
    projectId: "project-1",
    threadId,
    viewerDocumentId: "viewer-document-1",
    ...overrides,
  };
}

test("thread switch clears first and rejects every late prior reservation", () => {
  const controller = new ActiveThreadSelectionHighlightController();
  const events: string[] = [];
  const clear = (_target: unknown, owner: string) => {
    assert.equal(owner, ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER);
    events.push("clear");
    return true;
  };
  const replace = (
    viewerDocumentId: string,
    owner: string,
    regions: DrawableHighlightRegion[],
  ) => {
    assert.equal(owner, ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER);
    events.push(
      `replace:${viewerDocumentId}:${regions.map((region) => region.page_index).join(",")}`,
    );
    return { status: "applied" as const };
  };
  const reservationA = controller.reconcileScope(scope("thread-a"), clear);
  assert.ok(reservationA);
  assert.equal(
    controller.apply(reservationA, [regionA], {
      clear,
      replace,
      reportFailure: (error) => assert.fail(String(error)),
    }),
    true,
  );

  const reservationB = controller.reconcileScope(
    scope("thread-b", { pageStart: 1, pageEnd: 9 }),
    clear,
  );
  assert.ok(reservationB);
  assert.equal(
    controller.apply(reservationA, [regionA], {
      clear,
      replace,
      reportFailure: (error) => assert.fail(String(error)),
    }),
    false,
  );
  assert.equal(
    controller.apply(reservationB, [regionB], {
      clear,
      replace,
      reportFailure: (error) => assert.fail(String(error)),
    }),
    true,
  );

  assert.deepEqual(events, [
    "clear",
    "replace:viewer-document-1:2",
    "clear",
    "replace:viewer-document-1:4",
  ]);
});

test("no thread and current failures leave the active owner empty", () => {
  const controller = new ActiveThreadSelectionHighlightController();
  const events: string[] = [];
  const clear = () => {
    events.push("clear");
    return true;
  };
  const reservation = controller.reconcileScope(scope("thread-a"), clear);
  assert.ok(reservation);
  const failure = new Error("query failed");
  assert.equal(
    controller.fail(reservation, failure, {
      clear,
      reportFailure: (error) => {
        assert.equal(error, failure);
        events.push("reported");
      },
    }),
    true,
  );
  assert.equal(controller.reconcileScope(null, clear), null);
  controller.dispose(clear);

  assert.deepEqual(events, ["clear", "clear", "reported", "clear", "clear"]);
});

test("effect cleanup invalidates old work while allowing a strict-mode remount", () => {
  const controller = new ActiveThreadSelectionHighlightController();
  const clear = () => true;
  const beforeCleanup = controller.reconcileScope(scope("thread-a"), clear);
  assert.ok(beforeCleanup);

  controller.dispose(clear);
  const afterRemount = controller.reconcileScope(scope("thread-b"), clear);
  assert.ok(afterRemount);
  assert.equal(
    controller.apply(beforeCleanup, [regionA], {
      clear,
      replace: () => ({ status: "applied" }),
      reportFailure: (error) => assert.fail(String(error)),
    }),
    false,
  );
  assert.equal(
    controller.apply(afterRemount, [regionB], {
      clear,
      replace: () => ({ status: "applied" }),
      reportFailure: (error) => assert.fail(String(error)),
    }),
    true,
  );
});

test("region merging retains optimistic geometry until the durable response catches up", () => {
  assert.deepEqual(mergeActiveThreadHighlightRegions([regionA], [regionB]), [
    regionA,
    regionB,
  ]);
  assert.deepEqual(mergeActiveThreadHighlightRegions([regionA], [regionB]), [
    regionA,
    regionB,
  ]);
  assert.deepEqual(
    mergeActiveThreadHighlightRegions([regionA, regionB], [regionB]),
    [regionA, regionB],
  );
});

test("handoff projection is document and page scoped without acknowledging empty or partial views", () => {
  const handoff = {
    apiUrl: "http://api.test",
    entries: [
      {
        backendDocumentId: "backend-document-1",
        highlightRegions: [regionA, regionB],
        id: "entry-a",
        viewerDocumentId: "viewer-document-1",
      },
      {
        backendDocumentId: "backend-document-2",
        highlightRegions: [{ ...regionA, page_index: 3 }],
        id: "entry-b",
        viewerDocumentId: "viewer-document-2",
      },
    ],
    projectId: "project-1",
    revision: 7,
    submissionId: "submission-1",
    threadId: "thread-a",
  } as unknown as ActiveThreadSelectionHandoff;

  const current = projectActiveThreadSelectionHandoff(
    scope("thread-a", { pageEnd: 2, pageStart: 2 }),
    handoff,
  );
  assert.ok(current);
  assert.deepEqual(current.regions, [regionA]);
  assert.deepEqual(durableHandoffAcknowledgements(current, []), []);

  const laterPageWindow = projectActiveThreadSelectionHandoff(
    scope("thread-a", { pageEnd: 4, pageStart: 4 }),
    handoff,
  );
  assert.ok(laterPageWindow);
  assert.deepEqual(laterPageWindow.regions, [regionB]);

  const submittedOtherDocument = projectActiveThreadSelectionHandoff(
    scope("thread-a", {
      backendDocumentId: "backend-document-2",
      pageEnd: 3,
      pageStart: 3,
      viewerDocumentId: "viewer-document-2",
    }),
    handoff,
  );
  assert.ok(submittedOtherDocument);
  assert.deepEqual(submittedOtherDocument.regions, [
    { ...regionA, page_index: 3 },
  ]);

  const partial = projectActiveThreadSelectionHandoff(
    scope("thread-a", { pageEnd: 4, pageStart: 2 }),
    handoff,
  );
  assert.ok(partial);
  assert.deepEqual(durableHandoffAcknowledgements(partial, [regionA]), [
    { entryId: "entry-a", regions: [regionA] },
  ]);

  const otherDocument = projectActiveThreadSelectionHandoff(
    scope("thread-a", {
      backendDocumentId: "backend-document-3",
      viewerDocumentId: "viewer-document-3",
    }),
    handoff,
  );
  assert.ok(otherDocument);
  assert.deepEqual(otherDocument.entries, []);
  assert.deepEqual(
    durableHandoffAcknowledgements(otherDocument, [regionA]),
    [],
  );
});

test("apply failures report once per unchanged readiness episode", () => {
  const reporter = new ActiveThreadApplyFailureReporter();
  const firstEpisode = {};
  const nextEpisode = {};
  const errors: string[] = [];
  const failure = new Error("annotations unavailable");

  const publish = (error: unknown) => errors.push(String(error));
  reporter.report(firstEpisode, failure, publish);
  reporter.report(firstEpisode, failure, publish);
  reporter.report(nextEpisode, failure, publish);
  assert.equal(errors.length, 2);

  reporter.acceptSuccess();
  reporter.report(nextEpisode, failure, publish);
  assert.equal(errors.length, 3);
});
