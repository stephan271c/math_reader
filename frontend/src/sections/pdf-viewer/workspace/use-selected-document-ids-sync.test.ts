import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { useSelectedDocumentIdsSync } from "./use-selected-document-ids-sync";

function viewerStateWithOpenDocuments(documentIds: string[]): ViewerState {
  return {
    activeDocumentId: documentIds[0] ?? null,
    openDocumentIds: documentIds,
    documents: Object.fromEntries(
      documentIds.map((documentId) => [
        documentId,
        createProjectViewerDocumentSnapshot({
          id: documentId,
          name: `${documentId}.pdf`,
          status: "loaded",
          error: null,
        }),
      ]),
    ),
  };
}

function SyncHarness({
  isWorkspaceRestored,
  selectedDocumentIds,
  setSelectedDocumentIds,
  viewerState,
  localUploadBackendDocumentIds = {},
}: {
  isWorkspaceRestored: boolean;
  localUploadBackendDocumentIds?: Record<string, string>;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  viewerState: ViewerState;
}) {
  useSelectedDocumentIdsSync({
    isWorkspaceRestored,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
      getViewerState: () => viewerState,
    }),
    viewerState,
  });

  return null;
}

test("selected document ID sync waits for workspace hydration", async () => {
  const viewerState = viewerStateWithOpenDocuments([
    "document-a",
    "document-b",
  ]);
  const updates: string[][] = [];

  const view = render(
    createElement(SyncHarness, {
      isWorkspaceRestored: false,
      selectedDocumentIds: [],
      setSelectedDocumentIds: (documentIds) => updates.push(documentIds),
      viewerState,
    }),
  );

  await act(async () => undefined);
  assert.equal(updates.length, 0);

  view.rerender(
    createElement(SyncHarness, {
      isWorkspaceRestored: true,
      selectedDocumentIds: [],
      setSelectedDocumentIds: (documentIds) => updates.push(documentIds),
      viewerState,
    }),
  );

  await waitFor(() => {
    assert.deepEqual(updates, [["document-a", "document-b"]]);
  });
});

test("selected document ID sync skips equivalent route state writes", async () => {
  const viewerState = viewerStateWithOpenDocuments([
    "document-a",
    "document-b",
  ]);
  const updates: string[][] = [];

  render(
    createElement(SyncHarness, {
      isWorkspaceRestored: true,
      selectedDocumentIds: ["document-a", "document-b"],
      setSelectedDocumentIds: (documentIds) => updates.push(documentIds),
      viewerState,
    }),
  );

  await act(async () => undefined);
  assert.equal(updates.length, 0);
});

test("selected document ID sync skips unresolved local preview IDs", async () => {
  const viewerState: ViewerState = {
    activeDocumentId: "document-a",
    openDocumentIds: ["document-a", "viewer-temp"],
    documents: {
      "document-a": createProjectViewerDocumentSnapshot({
        id: "document-a",
        name: "document-a.pdf",
        status: "loaded",
        error: null,
      }),
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const updates: string[][] = [];

  render(
    createElement(SyncHarness, {
      isWorkspaceRestored: true,
      selectedDocumentIds: [],
      setSelectedDocumentIds: (documentIds) => updates.push(documentIds),
      viewerState,
    }),
  );

  await waitFor(() => {
    assert.deepEqual(updates, [["document-a"]]);
  });
});

test("selected document ID sync uses backend IDs for synced local previews and dedupes", async () => {
  const viewerState: ViewerState = {
    activeDocumentId: "viewer-temp",
    openDocumentIds: ["viewer-temp", "document-b", "viewer-unresolved"],
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      "document-b": createProjectViewerDocumentSnapshot({
        id: "document-b",
        name: "document-b.pdf",
        status: "loaded",
        error: null,
      }),
      "viewer-unresolved": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-unresolved",
        name: "Unresolved.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const updates: string[][] = [];

  render(
    createElement(SyncHarness, {
      isWorkspaceRestored: true,
      localUploadBackendDocumentIds: {
        "viewer-temp": "document-b",
      },
      selectedDocumentIds: [],
      setSelectedDocumentIds: (documentIds) => updates.push(documentIds),
      viewerState,
    }),
  );

  await waitFor(() => {
    assert.deepEqual(updates, [["document-b"]]);
  });
});

test("selected document ID sync emits the document snapshot captured by each render", async () => {
  const firstSettlement = createDeferred<void>();
  const secondSettlement = createDeferred<void>();
  const updates: string[][] = [];
  let callCount = 0;
  const setSelectedDocumentIds = async (documentIds: string[]) => {
    updates.push(documentIds);
    const settlement = callCount === 0 ? firstSettlement : secondSettlement;
    callCount += 1;
    await settlement.promise;
  };
  const view = render(
    createElement(SyncHarness, {
      isWorkspaceRestored: true,
      selectedDocumentIds: [],
      setSelectedDocumentIds,
      viewerState: viewerStateWithOpenDocuments(["document-a"]),
    }),
  );
  await waitFor(() => assert.deepEqual(updates, [["document-a"]]));

  view.rerender(
    createElement(SyncHarness, {
      isWorkspaceRestored: true,
      selectedDocumentIds: [],
      setSelectedDocumentIds,
      viewerState: viewerStateWithOpenDocuments(["document-b"]),
    }),
  );
  await waitFor(() =>
    assert.deepEqual(updates, [["document-a"], ["document-b"]]),
  );

  secondSettlement.resolve();
  firstSettlement.resolve();
  await act(async () =>
    Promise.all([firstSettlement.promise, secondSettlement.promise]),
  );
  assert.deepEqual(updates, [["document-a"], ["document-b"]]);
});

function createDeferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}
