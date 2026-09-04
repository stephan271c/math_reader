import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement, useSyncExternalStore } from "react";
import { hydrateRoot } from "react-dom/client";
import { renderToString } from "react-dom/server";

import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import {
  createPdfViewerRuntimeStore,
  EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT,
  getPdfViewerRuntimeServerSnapshot,
} from "./pdf-viewer-runtime-store";

function projectDocument(id = "backend-doc") {
  return createProjectViewerDocumentSnapshot({
    id,
    name: "Paper.pdf",
    status: "loaded",
    error: null,
  });
}

test("runtime store commands observe earlier writes in the same tick", () => {
  const store = createPdfViewerRuntimeStore();

  store.openDocumentSnapshot(projectDocument(), []);
  store.setActiveDocument("backend-doc");
  store.setDocumentCurrentPage("backend-doc", 7);

  const snapshot = store.getSnapshot();
  assert.deepEqual(snapshot.viewerState.openDocumentIds, ["backend-doc"]);
  assert.equal(snapshot.viewerState.activeDocumentId, "backend-doc");
  assert.equal(snapshot.currentPageByDocument["backend-doc"], 7);
});

test("runtime store installs immutable snapshots and notifies once per effective commit", () => {
  const store = createPdfViewerRuntimeStore();
  const initialSnapshot = store.getSnapshot();
  const observedSnapshots: unknown[] = [];
  store.subscribe(() => {
    observedSnapshots.push(store.getSnapshot());
  });

  store.openLocalPreviewDocument({
    fileName: "Local.pdf",
    viewerDocumentId: "viewer-temp",
  });

  const installedSnapshot = store.getSnapshot();
  assert.notEqual(installedSnapshot, initialSnapshot);
  assert.deepEqual(observedSnapshots, [installedSnapshot]);
  assert.equal(Object.isFrozen(installedSnapshot), true);
  assert.equal(Object.isFrozen(installedSnapshot.viewerState), true);
  assert.equal(
    Object.isFrozen(installedSnapshot.viewerState.openDocumentIds),
    true,
  );
  assert.equal(Object.isFrozen(installedSnapshot.viewerState.documents), true);
  assert.equal(
    Object.isFrozen(installedSnapshot.viewerState.documents["viewer-temp"]),
    true,
  );
  assert.equal(Object.isFrozen(installedSnapshot.currentPageByDocument), true);
});

test("runtime store leaves previous nested snapshots unchanged after later commands", () => {
  const store = createPdfViewerRuntimeStore();
  store.openDocumentSnapshot(projectDocument(), []);
  const previousSnapshot = store.getSnapshot();
  const previousDocument =
    previousSnapshot.viewerState.documents["backend-doc"];

  store.upsertLoadSnapshot({
    id: "backend-doc",
    name: "Renamed.pdf",
    status: "error",
    error: "Render failed.",
  });

  const nextSnapshot = store.getSnapshot();
  assert.notEqual(nextSnapshot, previousSnapshot);
  assert.notEqual(
    nextSnapshot.viewerState.documents["backend-doc"],
    previousDocument,
  );
  assert.equal(previousDocument.name, "Paper.pdf");
  assert.equal(previousDocument.status, "loaded");
  assert.equal(previousDocument.error, null);
  assert.deepEqual(previousSnapshot.viewerState.openDocumentIds, [
    "backend-doc",
  ]);
  assert.equal(
    nextSnapshot.viewerState.documents["backend-doc"].name,
    "Renamed.pdf",
  );
});

test("page updates notify subscribers without replacing installed viewer state", () => {
  const store = createPdfViewerRuntimeStore();
  store.openDocumentSnapshot(projectDocument(), ["backend-doc"]);
  const before = store.getSnapshot();
  const observed: unknown[] = [];
  store.subscribe(() => observed.push(store.getSnapshot()));

  store.setDocumentCurrentPage("backend-doc", 7);

  const after = store.getSnapshot();
  assert.deepEqual(observed, [after]);
  assert.notEqual(after, before);
  assert.equal(after.viewerState, before.viewerState);
  assert.equal(after.viewerState.documents, before.viewerState.documents);
  assert.equal(
    after.viewerState.documents["backend-doc"],
    before.viewerState.documents["backend-doc"],
  );
  assert.equal(
    after.viewerState.openDocumentIds,
    before.viewerState.openDocumentIds,
  );
  assert.deepEqual(after.currentPageByDocument, { "backend-doc": 7 });
  assert.deepEqual(before.currentPageByDocument, {});
  assert.equal(Object.isFrozen(after.currentPageByDocument), true);

  store.setDocumentCurrentPage("backend-doc", 7);
  assert.equal(observed.length, 1);
  store.clearDocumentCurrentPage("backend-doc");
  assert.equal(observed.length, 2);
  assert.equal(store.getSnapshot().viewerState, before.viewerState);
  assert.deepEqual(store.getSnapshot().currentPageByDocument, {});
});

test("new document and manager input remains detached from installed snapshots", () => {
  const store = createPdfViewerRuntimeStore();
  const document = { ...projectDocument() };
  const order = ["backend-doc"];
  store.openDocumentSnapshot(document, order);
  const before = store.getSnapshot();
  document.name = "Mutated.pdf";
  order.push("other-doc");
  assert.equal(before.viewerState.documents["backend-doc"].name, "Paper.pdf");
  assert.deepEqual(before.viewerState.openDocumentIds, ["backend-doc"]);

  const managerDocument = { ...projectDocument("other-doc") };
  const managerOrder = ["other-doc", "backend-doc"];
  store.syncManagerSnapshot({
    activeDocumentId: "other-doc",
    documentOrder: managerOrder,
    openDocuments: [managerDocument, projectDocument()],
  });
  const after = store.getSnapshot();
  managerDocument.name = "Changed externally.pdf";
  managerOrder.reverse();
  assert.notEqual(after.viewerState, before.viewerState);
  assert.notEqual(
    after.viewerState.openDocumentIds,
    before.viewerState.openDocumentIds,
  );
  assert.equal(after.viewerState.activeDocumentId, "other-doc");
  assert.equal(after.viewerState.documents["other-doc"].name, "Paper.pdf");
  assert.deepEqual(after.viewerState.openDocumentIds, [
    "other-doc",
    "backend-doc",
  ]);
  assert.equal(Object.isFrozen(after.viewerState.documents["other-doc"]), true);
  assert.equal(Object.isFrozen(after.viewerState.openDocumentIds), true);
});

test("runtime store suppresses notifications for semantic no-op transitions", () => {
  const store = createPdfViewerRuntimeStore();
  let notifications = 0;
  store.subscribe(() => {
    notifications += 1;
  });

  store.reset();
  store.setActiveDocument(null);
  store.setDocumentOrder([]);
  store.closeDocument("missing-document");
  store.setDocumentCurrentPage("missing-document", 0);
  assert.equal(notifications, 0);

  store.openDocumentSnapshot(projectDocument(), ["backend-doc"]);
  const openSnapshot = store.getSnapshot();
  assert.equal(notifications, 1);

  store.openDocumentSnapshot(projectDocument(), ["backend-doc"]);
  store.syncManagerSnapshot({
    activeDocumentId: null,
    documentOrder: ["backend-doc"],
    openDocuments: [
      {
        id: "backend-doc",
        name: "Paper.pdf",
        status: "loaded",
        error: null,
      },
    ],
  });
  assert.equal(store.getSnapshot(), openSnapshot);
  assert.equal(notifications, 1);
});

test("runtime store preserves local preview identity through load, failure, and close", () => {
  const store = createPdfViewerRuntimeStore();
  store.openLocalPreviewDocument({
    fileName: "Local.pdf",
    viewerDocumentId: "viewer-temp",
  });

  let localDocument = store.getSnapshot().viewerState.documents["viewer-temp"];
  assert.equal(localDocument.source, "local-upload");
  assert.equal(localDocument.name, "Local.pdf");
  assert.equal(localDocument.status, "loading");

  store.syncManagerSnapshot({
    activeDocumentId: "viewer-temp",
    documentOrder: ["viewer-temp"],
    openDocuments: [
      {
        id: "viewer-temp",
        status: "loaded",
        error: null,
      },
    ],
  });
  localDocument = store.getSnapshot().viewerState.documents["viewer-temp"];
  assert.equal(localDocument.source, "local-upload");
  assert.equal(localDocument.name, "Local.pdf");
  assert.equal(localDocument.status, "loaded");

  assert.equal(
    store.markLocalPreviewOpenFailed(
      "viewer-temp",
      "Viewer rejected PDF",
      "Fallback.pdf",
    ),
    true,
  );
  localDocument = store.getSnapshot().viewerState.documents["viewer-temp"];
  assert.equal(localDocument.name, "Local.pdf");
  assert.equal(localDocument.status, "error");
  assert.equal(localDocument.error, "Viewer rejected PDF");

  store.closeDocument("viewer-temp");
  assert.equal(store.getSnapshot(), EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);
  assert.equal(
    store.markLocalPreviewOpenFailed(
      "viewer-temp",
      "Late failure",
      "Fallback.pdf",
    ),
    false,
  );
});

test("runtime store closes document and page state atomically", () => {
  const store = createPdfViewerRuntimeStore();
  store.openDocumentSnapshot(projectDocument(), []);
  store.setActiveDocument("backend-doc");
  store.setDocumentCurrentPage("backend-doc", 4);

  const observed: unknown[] = [];
  store.subscribe(() => {
    observed.push(store.getSnapshot());
  });
  store.closeDocument("backend-doc");

  assert.equal(observed.length, 1);
  assert.equal(observed[0], EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);
  assert.equal(
    store.getSnapshot().viewerState.documents["backend-doc"],
    undefined,
  );
  assert.equal(
    store.getSnapshot().currentPageByDocument["backend-doc"],
    undefined,
  );
});

test("runtime store reset is isolated and returns to the stable empty snapshot", () => {
  const firstStore = createPdfViewerRuntimeStore();
  const secondStore = createPdfViewerRuntimeStore();
  let notifications = 0;
  firstStore.subscribe(() => {
    notifications += 1;
  });

  assert.equal(firstStore.getSnapshot(), EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);
  assert.equal(secondStore.getSnapshot(), EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);
  firstStore.openDocumentSnapshot(projectDocument(), []);
  assert.notEqual(firstStore.getSnapshot(), secondStore.getSnapshot());

  firstStore.reset();
  firstStore.reset();
  assert.equal(firstStore.getSnapshot(), EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);
  assert.equal(secondStore.getSnapshot(), EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);
  assert.equal(notifications, 2);
});

test("runtime store server snapshot is stable and initial hydration agrees", async () => {
  const store = createPdfViewerRuntimeStore();
  const observed: unknown[] = [];

  function Probe() {
    const snapshot = useSyncExternalStore(
      store.subscribe,
      store.getSnapshot,
      getPdfViewerRuntimeServerSnapshot,
    );
    observed.push(snapshot);
    return createElement(
      "span",
      null,
      String(snapshot.viewerState.openDocumentIds.length),
    );
  }

  assert.equal(
    getPdfViewerRuntimeServerSnapshot(),
    EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT,
  );
  assert.equal(store.getSnapshot(), EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);
  assert.deepEqual(Object.keys(EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT), [
    "viewerState",
    "currentPageByDocument",
  ]);
  assert.equal(Object.isFrozen(EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT), true);
  assert.equal(
    Object.isFrozen(EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT.viewerState),
    true,
  );
  assert.equal(
    Object.isFrozen(
      EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT.viewerState.openDocumentIds,
    ),
    true,
  );
  assert.equal(
    Object.isFrozen(EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT.viewerState.documents),
    true,
  );
  assert.equal(
    Object.isFrozen(EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT.currentPageByDocument),
    true,
  );

  const element = createElement(Probe);
  const html = renderToString(element);
  assert.equal(html, "<span>0</span>");
  assert.equal(observed[0], EMPTY_PDF_VIEWER_RUNTIME_SNAPSHOT);

  const container = document.createElement("div");
  container.innerHTML = html;
  document.body.append(container);
  const hydrationErrors: unknown[][] = [];
  const originalConsoleError = console.error;
  console.error = (...args: unknown[]) => hydrationErrors.push(args);
  let root!: ReturnType<typeof hydrateRoot>;
  try {
    await act(async () => {
      root = hydrateRoot(container, element);
    });
    assert.equal(container.textContent, "0");
    assert.deepEqual(hydrationErrors, []);
  } finally {
    console.error = originalConsoleError;
    await act(async () => root.unmount());
    container.remove();
  }
});
