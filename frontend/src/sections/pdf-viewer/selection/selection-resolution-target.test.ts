import assert from "node:assert/strict";
import test from "node:test";

import type { ResolvedSelection } from "@/lib/api/backend";
import type { PendingSelectionAdmissionResult } from "@/providers/selection";
import {
  createHarness,
  deferred,
  endEvent,
  resolvedSelection,
  type BackendCall,
} from "./selection-resolution-controller-test-support";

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
  await harness.waitForDraftSettlement(7);
  assert.equal(harness.entries.length, 0);
  assert.equal(harness.draft?.revision, 7);

  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 8, "stale"));
  assert.equal(harness.draft?.revision, 7);
  harness.setActiveDocument("viewer-a");

  const reserved = harness.controller.addDraftToContext(7);
  assert.equal(reserved?.ok, true);
  assert.equal(harness.controller.addDraftToContext(7), null);
  assert.equal(harness.entries.length, 1);
  assert.deepEqual(harness.clearedNative, ["viewer-a"]);
  assert.equal(harness.draft, null);
  assert.equal(calls.length, 1);
  assert.deepEqual(
    harness.installedHighlights,
    ["viewer-a"],
    "raw source stays highlighted before resolution returns",
  );

  resolution.resolve(resolvedSelection("backend-a", "resolved"));
  await harness.waitForAttemptSettlement("entry-1");
  assert.equal(harness.entries[0]?.status, "ready");
});

test("draft eligibility follows the current viewer-to-backend mapping without replacing its capture", async () => {
  const harness = createHarness({ backendIds: { "viewer-a": null } });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 4));
  await harness.waitForDraftSettlement(4);
  const rawSelection = harness.draft?.rawSelection;

  harness.setBackendDocumentId("viewer-a", "backend-a");
  harness.controller.reconcileOpenDocuments();

  assert.equal(harness.draft?.backendDocumentId, "backend-a");
  assert.equal(harness.draft?.revision, 4);
  assert.equal(harness.draft?.rawSelection, rawSelection);
  assert.equal(harness.controller.addDraftToContext(4)?.ok, true);
  assert.equal(harness.entries[0]?.backendDocumentId, "backend-a");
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
  await harness.waitForDraftSettlement(6);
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
  await harness.waitForAttemptSettlement("entry-1");
});
