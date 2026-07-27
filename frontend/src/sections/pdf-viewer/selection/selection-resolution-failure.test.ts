import assert from "node:assert/strict";
import test from "node:test";

import type { ResolvedSelection } from "@/lib/api/backend";
import {
  createHarness,
  deferred,
  endEvent,
  resolvedSelection,
} from "./selection-resolution-controller-test-support";

test("unsynced local selections remain drafts and cannot reserve context", async () => {
  const harness = createHarness({ backendIds: { "local-viewer": null } });
  harness.controller.handleSelectionEvent(endEvent("local-viewer", 1));
  await harness.waitForDraftSettlement(1);
  assert.equal(harness.draft?.backendDocumentId, null);
  assert.equal(harness.controller.addDraftToContext(1), null);
  assert.equal(harness.entries.length, 0);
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
  await fallbackHarness.waitForDraftSettlement(1);
  fallbackHarness.controller.addDraftToContext(1);
  await fallbackHarness.waitForAttemptSettlement("entry-1");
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
  await highlightHarness.waitForDraftSettlement(2);
  highlightHarness.controller.addDraftToContext(2);
  await highlightHarness.waitForAttemptSettlement("entry-1");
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

test("selection identity mismatch preserves raw context and never installs mismatched geometry", async () => {
  const harness = createHarness({
    resolveSelection: async () =>
      resolvedSelection("different-backend-document", "wrong document text"),
  });

  harness.controller.handleSelectionEvent(
    endEvent("viewer-a", 1, "same-document raw text"),
  );
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  await harness.waitForAttemptSettlement("entry-1");

  assert.equal(harness.entries[0]?.status, "ready");
  assert.equal(harness.entries[0]?.selection.text, "same-document raw text");
  assert.deepEqual(harness.installedHighlights, ["viewer-a"]);
  assert.equal(
    harness.reports.some(
      (event) =>
        event.type === "resolution-failed" &&
        event.error instanceof Error &&
        event.error.message.includes("document identity mismatch"),
    ),
    true,
  );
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
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  assert.equal(resolutionCalls, 1);

  harness.setActiveDocument("viewer-b");
  harness.controller.handleSelectionEvent(endEvent("viewer-b", 2));
  await harness.waitForDraftSettlement(2);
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

test("a refused owner clear does not restore a removed pending entry", async () => {
  const harness = createHarness({
    clearHighlightOwner: () => false,
  });
  harness.controller.handleSelectionEvent(endEvent("viewer-a", 1));
  await harness.waitForDraftSettlement(1);
  harness.controller.addDraftToContext(1);
  await harness.waitForAttemptSettlement("entry-1");
  const entryId = harness.entries[0]!.id;

  harness.controller.removeEntries([{ id: entryId }]);
  harness.controller.removeEntries([{ id: entryId }]);

  assert.deepEqual(harness.entries, []);
  assert.equal(harness.clearedHighlights.length, 1);
  assert.deepEqual(harness.reports, []);
});
