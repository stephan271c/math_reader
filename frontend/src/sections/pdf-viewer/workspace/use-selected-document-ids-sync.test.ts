import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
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
  isWorkspaceHydrated,
  selectedDocumentIds,
  setSelectedDocumentIds,
  viewerState,
}: {
  isWorkspaceHydrated: boolean;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  viewerState: ViewerState;
}) {
  useSelectedDocumentIdsSync({
    isWorkspaceHydrated,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
    viewerState,
  });

  return null;
}

test("selected document ID sync waits for workspace hydration", async () => {
  const viewerState = viewerStateWithOpenDocuments(["document-a", "document-b"]);
  const updates: string[][] = [];

  const view = render(
    createElement(SyncHarness, {
      isWorkspaceHydrated: false,
      selectedDocumentIds: [],
      setSelectedDocumentIds: (documentIds) => updates.push(documentIds),
      viewerState,
    }),
  );

  await act(async () => undefined);
  assert.equal(updates.length, 0);

  view.rerender(
    createElement(SyncHarness, {
      isWorkspaceHydrated: true,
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
  const viewerState = viewerStateWithOpenDocuments(["document-a", "document-b"]);
  const updates: string[][] = [];

  render(
    createElement(SyncHarness, {
      isWorkspaceHydrated: true,
      selectedDocumentIds: ["document-a", "document-b"],
      setSelectedDocumentIds: (documentIds) => updates.push(documentIds),
      viewerState,
    }),
  );

  await act(async () => undefined);
  assert.equal(updates.length, 0);
});
