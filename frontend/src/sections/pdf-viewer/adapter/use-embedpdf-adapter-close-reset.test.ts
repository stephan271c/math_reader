import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act } from "@testing-library/react";

import {
  createDeferred,
  documentFixture,
  waitFor,
} from "@/sections/pdf-viewer/test-utils";
import type { PdfViewerRuntimeSnapshot } from "./pdf-viewer-runtime-store";
import {
  createDocumentManager,
  fileBackedBy,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";
import type { EmbedPdfDocumentState } from "./embedpdf-capabilities";

test("PDF adapter close removes only the closed backend document from public state", async () => {
  const documentId = "backend-doc";
  const otherDocumentId = "other-backend-doc";
  let openDocumentIds = [documentId, otherDocumentId];
  let activeDocumentId: string | null = documentId;
  const closeOrder: string[] = [];
  const documentsById: Record<string, EmbedPdfDocumentState> = {
    [documentId]: {
      id: documentId,
      name: "Backend.pdf",
      status: "loaded",
      error: null,
    },
    [otherDocumentId]: {
      id: otherDocumentId,
      name: "Other.pdf",
      status: "loaded",
      error: null,
    },
  };
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        closeOrder.push("viewer-close");
        openDocumentIds = openDocumentIds.filter(
          (candidateId) => candidateId !== closedDocumentId,
        );
        if (activeDocumentId === closedDocumentId) {
          activeDocumentId = openDocumentIds[0] ?? null;
        }
      },
    }),
    getActiveDocumentId: () => activeDocumentId,
    getDocumentOrder: () => [...openDocumentIds],
    getOpenDocuments: () =>
      openDocumentIds.map((openDocumentId) => documentsById[openDocumentId]),
    isDocumentOpen: (candidateId) => openDocumentIds.includes(candidateId),
  });
  const harness = renderLiveAdapterHarness({ docManager });
  harness.adapter.annotationAutosavePort.registerFlushHandler(
    async (viewerDocumentId) => {
      closeOrder.push(`flush:${viewerDocumentId}`);
    },
  );
  await runAfterViewerReady(
    harness,
    () =>
      harness.adapter.actions.openBackendDocument(documentFixture(documentId), {
        autoActivate: false,
      }),
    docManager,
  );

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      documentId,
      otherDocumentId,
    ]);
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      documentId,
    );
    assert.equal(harness.adapter.actions.isDocumentOpen(documentId), true);
  });

  await act(async () => {
    await harness.adapter.actions.closeDocument(documentId);
  });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      otherDocumentId,
    ]);
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      otherDocumentId,
    );
    assert.equal(harness.adapter.actions.isDocumentOpen(documentId), false);
    assert.equal(harness.adapter.actions.isDocumentOpen(otherDocumentId), true);
    assert.equal(
      harness.adapter.snapshot.viewerState.documents[documentId],
      undefined,
    );
    assert.deepEqual(
      harness.adapter.snapshot.viewerState.documents[otherDocumentId],
      {
        id: otherDocumentId,
        name: "Other.pdf",
        status: "loaded",
        error: null,
        source: "project",
      },
    );
  });
  assert.deepEqual(closeOrder, [`flush:${documentId}`, "viewer-close"]);
});

test("PDF adapter keeps the document open when the explicit annotation flush fails", async () => {
  const documentId = "backend-doc";
  let managerCloseCount = 0;
  const docManager = createDocumentManager({
    closeDocument: () => {
      managerCloseCount += 1;
      return { toPromise: async () => undefined };
    },
    getActiveDocumentId: () => documentId,
    getDocumentOrder: () => [documentId],
    getOpenDocuments: () => [
      {
        id: documentId,
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      },
    ],
    isDocumentOpen: (candidateId) => candidateId === documentId,
  });
  const harness = renderLiveAdapterHarness({ docManager });
  harness.adapter.annotationAutosavePort.registerFlushHandler(async () => {
    throw new Error("save failed");
  });
  await runAfterViewerReady(
    harness,
    () =>
      harness.adapter.actions.openBackendDocument(documentFixture(documentId), {
        autoActivate: false,
      }),
    docManager,
  );

  await act(async () => {
    await assert.doesNotReject(() =>
      harness.adapter.actions.closeDocument(documentId),
    );
  });

  assert.equal(managerCloseCount, 0);
  assert.equal(harness.adapter.actions.isDocumentOpen(documentId), true);
});

test("PDF adapter close stays UI-safe when post-close manager sync throws", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const documentId = "backend-doc";
  let open = true;
  const docManager = createDocumentManager({
    closeDocument: () => ({
      toPromise: async () => {
        open = false;
      },
    }),
    getActiveDocumentId: () => (open ? documentId : null),
    getDocumentOrder: () => (open ? [documentId] : []),
    getOpenDocuments: () => {
      if (!open) {
        throw new Error("Manager sync failed");
      }
      return [
        {
          id: documentId,
          name: "Backend.pdf",
          status: "loaded",
          error: null,
        },
      ];
    },
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
  });
  const harness = renderLiveAdapterHarness({ docManager });
  await runAfterViewerReady(
    harness,
    () =>
      harness.adapter.actions.openBackendDocument(documentFixture(documentId), {
        autoActivate: false,
      }),
    docManager,
  );

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      documentId,
    ]);
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      documentId,
    );
    assert.equal(harness.adapter.actions.isDocumentOpen(documentId), true);
  });

  await act(async () => {
    await assert.doesNotReject(() =>
      harness.adapter.actions.closeDocument(documentId),
    );
  });

  assert.equal(consoleError.mock.callCount(), 1);
  assert.deepEqual(consoleError.mock.calls[0]?.arguments.slice(0, 1), [
    "Failed to sync PDF viewer state",
  ]);
  assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, []);
  assert.equal(harness.adapter.snapshot.viewerState.activeDocumentId, null);
  assert.equal(
    harness.adapter.snapshot.viewerState.documents[documentId],
    undefined,
  );
  assert.equal(harness.adapter.actions.isDocumentOpen(documentId), false);
});

test("PDF adapter cleans local preview artifacts when reset before viewer open", async () => {
  const buffer = new Uint8Array([1, 2, 3]).buffer;
  const bufferRead = createDeferred<ArrayBuffer>();
  const docManager = createDocumentManager();
  const harness = renderLiveAdapterHarness({ docManager });
  const file = {
    arrayBuffer: () => bufferRead.promise,
    name: "Local.pdf",
    type: "application/pdf",
  } as File;
  let openResult!: Promise<string>;

  act(() => {
    openResult = harness.adapter.actions.openLocalBuffer({
      file,
      fileName: "Local.pdf",
      tempId: "viewer-temp",
    });
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await Promise.resolve();
  });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.viewerState.openDocumentIds.includes(
        "viewer-temp",
      ),
      true,
    ),
  );
  harness.rerender({ projectId: "project-2" });

  await act(async () => {
    bufferRead.resolve(buffer);
    await assert.doesNotReject(() => openResult);
  });

  assertNoViewerDocument(harness.adapter.snapshot, "viewer-temp");
});

test("PDF adapter removes visible preview when reset after viewer open starts", async () => {
  let managerOpen = false;
  const managerOpenStarted = createDeferred<void>();
  const managerOpenCanFinish = createDeferred<void>();
  const docManager = createDocumentManager({
    closeDocument: () => {
      managerOpen = false;
      return { toPromise: async () => undefined };
    },
    isDocumentOpen: (documentId) => managerOpen && documentId === "viewer-temp",
    openDocumentBuffer: () => ({
      toPromise: async () => {
        managerOpen = true;
        managerOpenStarted.resolve();
        await managerOpenCanFinish.promise;
      },
    }),
  });
  const harness = renderLiveAdapterHarness({ docManager });
  let openResult!: Promise<string>;

  act(() => {
    openResult = harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
      fileName: "Local.pdf",
      tempId: "viewer-temp",
    });
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
    await managerOpenStarted.promise;
  });
  harness.rerender({ projectId: "project-2" });

  await act(async () => {
    managerOpenCanFinish.resolve();
    await assert.doesNotReject(() => openResult);
  });

  assertNoViewerDocument(harness.adapter.snapshot, "viewer-temp");
});

test("PDF adapter removes local preview artifacts after a failed viewer open", async () => {
  const docManager = createDocumentManager({
    openDocumentBuffer: () => ({
      toPromise: async () => {
        throw new Error("Viewer rejected local PDF");
      },
    }),
  });
  const harness = renderLiveAdapterHarness({ docManager });

  await assert.rejects(
    () =>
      runAfterViewerReady(harness, () =>
        harness.adapter.actions.openLocalBuffer({
          file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
          fileName: "Local.pdf",
          tempId: "viewer-temp",
        }),
      ),
    { message: "Viewer rejected local PDF" },
  );

  assertNoViewerDocument(harness.adapter.snapshot, "viewer-temp");
});

function assertNoViewerDocument(
  snapshot: PdfViewerRuntimeSnapshot,
  viewerDocumentId: string,
): void {
  assert.equal(
    snapshot.viewerState.openDocumentIds.includes(viewerDocumentId),
    false,
  );
  assert.equal(snapshot.viewerState.documents[viewerDocumentId], undefined);
}
