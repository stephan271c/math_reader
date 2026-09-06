import assert from "node:assert/strict";
import test from "node:test";

import type { ResolvedSelection } from "@/lib/api/backend";
import {
  createHarness,
  deferred,
  endEvent,
  resolvedSelection,
} from "./selection-resolution-controller-test-support";

test("add revalidates a draft whose backend mapping was removed before reservation", async () => {
  const harness = createHarness();
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 5));
  await harness.waitForDraftSettlement(5);

  harness.setBackendDocumentId("viewer-a", null);

  assert.equal(harness.controller.addDraftToContext(5), null);
  assert.equal(harness.draft?.backendDocumentId, null);
  assert.equal(harness.draft?.revision, 5);
  assert.equal(harness.entries.length, 0);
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
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 2, "B raw"));
  await harness.waitForDraftSettlement(2);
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
  await harness.waitForAttemptSettlement("entry-2");
  a.resolve(resolvedSelection("backend-a", "A resolved"));
  await harness.waitForAttemptSettlement("entry-1");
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
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 2));
  await harness.waitForDraftSettlement(2);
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
  await Promise.all([
    harness.waitForAttemptSettlement("entry-1"),
    harness.waitForAttemptSettlement("entry-2"),
  ]);
  assert.equal(harness.entries[0]?.selection.text, "B resolved");
});

test("project reconciliation aborts resolution while retaining a ready raw draft", async () => {
  const resolution = deferred<ResolvedSelection>();
  let signal: AbortSignal | undefined;
  const harness = createHarness({
    resolveSelection: (call) => {
      signal = call.signal;
      return resolution.promise;
    },
  });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  harness.reconcileProject("project-2");
  assert.equal(signal?.aborted, true);

  resolution.resolve(resolvedSelection("backend-a", "stale resolved"));
  await harness.waitForAttemptSettlement("entry-1");
  assert.equal(harness.entries[0]?.status, "ready");
  assert.equal(harness.entries[0]?.selection.text, "viewer-a raw");
  assert.deepEqual(harness.clearedHighlights, ["viewer-a"]);
  assert.equal(harness.installedHighlights.length, 1);
});

test("active-document reconciliation clears only the live draft", async () => {
  const harness = createHarness();
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  await harness.waitForAttemptSettlement("entry-1");
  assert.equal(harness.entries[0]?.status, "ready");

  harness.controller.handleSelectionEvent(endEvent("viewer-a", 2, "new draft"));
  await harness.waitForDraftSettlement(2);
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

test("runtime dispose preserves ready entries and settles resolving entries as raw drafts", async () => {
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
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  await harness.waitForAttemptSettlement("entry-1");
  assert.equal(harness.entries[0]?.status, "ready");

  harness.setActiveDocument("viewer-a");
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 2));
  await harness.waitForDraftSettlement(2);
  harness.controller.addDraftToContext(2);
  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 3, "draft B"));
  await harness.waitForDraftSettlement(3);
  assert.equal(harness.draft?.revision, 3);

  harness.controller.dispose();
  assert.equal(pendingASignal?.aborted, true);
  assert.equal(harness.draft, null);
  assert.deepEqual(
    harness.entries.map(({ backendDocumentId, status }) => ({
      backendDocumentId,
      status,
    })),
    [
      { backendDocumentId: "backend-b", status: "ready" },
      { backendDocumentId: "backend-a", status: "ready" },
    ],
  );
  assert.deepEqual(harness.clearedHighlights, ["viewer-a"]);

  pendingA.resolve(resolvedSelection("backend-a", "stale A"));
  await harness.waitForAttemptSettlement("entry-2");
  assert.equal(harness.entries.length, 2);
  assert.equal(harness.entries[1]?.selection.text, "viewer-a raw");
  assert.equal(harness.installedHighlights.length, 3);
});
