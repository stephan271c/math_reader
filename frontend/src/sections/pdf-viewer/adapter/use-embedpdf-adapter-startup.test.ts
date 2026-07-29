import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act } from "@testing-library/react";

import { documentFixture, waitFor } from "@/sections/pdf-viewer/test-utils";
import {
  createDocumentManager,
  createHydrationDeadlineScheduler,
  createStatefulDocumentManager,
  fileBackedBy,
  installPdfFetch,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";

test("a hydration viewer-startup deadline fails cleanly and Retry starts a fresh viewer", async (t) => {
  installPdfFetch(t);
  const deadline = createHydrationDeadlineScheduler();
  const docManager = createStatefulDocumentManager();
  const harness = renderLiveAdapterHarness({
    docManager,
    hydrationDeadline: { scheduler: deadline.scheduler, timeoutMs: 1 },
  });

  let timedOutOpen!: Promise<void>;
  act(() => {
    timedOutOpen = harness.adapter.actions.openBackendDocumentForHydration(
      documentFixture("backend-doc"),
    );
  });
  const timedOut = assert.rejects(timedOutOpen, {
    message:
      "The PDF viewer took too long to prepare this workspace. Retry to start a clean attempt.",
  });
  await waitFor(() => assert.equal(deadline.activeCount(), 1));
  const timedOutMountKey = harness.adapter.viewerMount.mountKey;
  await act(async () => {
    deadline.expire();
    await timedOut;
  });
  assert.equal(deadline.activeCount(), 0);
  assert.equal(harness.adapter.viewerMount.enabled, false);

  let retryOpen!: Promise<void>;
  act(() => {
    retryOpen = harness.adapter.actions.openBackendDocumentForHydration(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  assert.notEqual(harness.adapter.viewerMount.mountKey, timedOutMountKey);
  await act(async () => {
    harness.markViewerReady(docManager);
    await retryOpen;
  });

  assert.equal(deadline.activeCount(), 0);
  assert.equal(docManager.isDocumentOpen("backend-doc"), true);
});

test("unmount cancels pending hydration readiness and its deadline", async (t) => {
  installPdfFetch(t);
  const deadline = createHydrationDeadlineScheduler();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    hydrationDeadline: { scheduler: deadline.scheduler, timeoutMs: 1 },
  });

  let pendingOpen!: Promise<void>;
  act(() => {
    pendingOpen = harness.adapter.actions.openBackendDocumentForHydration(
      documentFixture("backend-doc"),
    );
  });
  const cancelled = assert.rejects(
    pendingOpen,
    /PDF workspace hydration attempt was replaced\./,
  );
  await waitFor(() => assert.equal(deadline.activeCount(), 1));

  await act(async () => {
    harness.unmount();
    await cancelled;
  });
  assert.equal(deadline.activeCount(), 0);
});

test("the first backend open starts the dormant viewer and the viewer stays started", async (t) => {
  installPdfFetch(t);
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
  });

  assert.equal(harness.adapter.viewerMount.enabled, false);

  let firstOpen!: Promise<void>;
  act(() => {
    firstOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
    );
  });
  await waitFor(() => {
    assert.equal(harness.adapter.viewerMount.enabled, true);
  });

  await act(async () => {
    harness.markViewerReady();
    await firstOpen;
  });
  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      "backend-doc",
    ]);
    assert.equal(harness.adapter.viewerMount.enabled, true);
  });

  await act(async () => {
    await harness.adapter.actions.closeDocument("backend-doc");
  });
  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, []);
    assert.equal(harness.adapter.viewerMount.enabled, true);
  });
});

test("PDF adapter stays dormant when an empty workspace changes projects", () => {
  const harness = renderLiveAdapterHarness({
    docManager: createDocumentManager(),
  });

  assert.equal(harness.adapter.viewerMount.enabled, false);
  harness.rerender({ projectId: "project-2" });
  assert.equal(harness.adapter.viewerMount.enabled, false);
});

test("a retained no-project local open requests the resolved project viewer", async () => {
  const docManager = createStatefulDocumentManager();
  const harness = renderLiveAdapterHarness({
    docManager,
    projectId: "",
  });
  const retainedOpenLocalBuffer = harness.adapter.actions.openLocalBuffer;
  const noProjectReadyCallback = harness.adapter.viewerMount.onViewerReady;

  harness.rerender({ projectId: "project-created" });
  assert.equal(harness.adapter.viewerMount.enabled, false);

  let open!: Promise<string>;
  act(() => {
    open = retainedOpenLocalBuffer({
      file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
      fileName: "Local.pdf",
      tempId: "local-preview",
    });
  });
  await waitFor(() => {
    assert.equal(harness.adapter.viewerMount.enabled, true);
    assert.notEqual(
      harness.adapter.viewerMount.onViewerReady,
      noProjectReadyCallback,
    );
  });

  await act(async () => {
    harness.markViewerReady(docManager);
    await open;
  });

  assert.equal(docManager.isDocumentOpen("local-preview"), true);
  assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
    "local-preview",
  ]);
  assert.equal(
    harness.adapter.snapshot.viewerState.activeDocumentId,
    "local-preview",
  );
});

test("cached project hydration survives the started-project scope transition", async (t) => {
  installPdfFetch(t);
  const projectAManager = createStatefulDocumentManager();
  const projectBManager = createStatefulDocumentManager();
  const projectBDocument = documentFixture("project-b-persisted-document");
  let hydrationOpen: Promise<void> | null = null;
  const harness = renderLiveAdapterHarness({
    docManager: projectAManager,
    hydrationDocumentByProjectId: {
      "project-b": projectBDocument,
    },
    onHydrationOpen: (open) => {
      hydrationOpen = open;
    },
    projectId: "project-a",
  });

  await runAfterViewerReady(
    harness,
    () =>
      harness.adapter.actions.openBackendDocument(
        documentFixture("project-a-document"),
      ),
    projectAManager,
  );
  assert.equal(projectAManager.isDocumentOpen("project-a-document"), true);

  harness.rerender({ projectId: "project-b" });
  await waitFor(() => {
    assert.ok(hydrationOpen);
    assert.equal(harness.adapter.viewerMount.enabled, true);
  });

  await act(async () => {
    harness.markViewerReady(projectBManager);
    await hydrationOpen;
  });
  assert.equal(
    projectAManager.isDocumentOpen("project-b-persisted-document"),
    false,
  );
  assert.equal(
    projectBManager.isDocumentOpen("project-b-persisted-document"),
    true,
  );
  assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
    "project-b-persisted-document",
  ]);
});
