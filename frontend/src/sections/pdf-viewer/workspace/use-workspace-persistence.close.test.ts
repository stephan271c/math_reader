import assert from "node:assert/strict";
import { test } from "node:test";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import { createWorkspacePreferencesFromViewerState } from "./use-workspace-persistence";

test("closed synced local preview removes backend workspace preferences", () => {
  const viewerDocumentId = "local-viewer-doc";
  const backendDocumentId = "backend-doc";
  const remainingDocumentId = "remaining-doc";
  const projectDocuments = [
    documentFixture(backendDocumentId),
    documentFixture(remainingDocumentId),
  ];
  const openViewerState: ViewerState = {
    activeDocumentId: viewerDocumentId,
    openDocumentIds: [viewerDocumentId, remainingDocumentId],
    documents: {
      [viewerDocumentId]: createLocalUploadViewerDocumentSnapshot({
        viewerId: viewerDocumentId,
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      [remainingDocumentId]: createProjectViewerDocumentSnapshot({
        id: remainingDocumentId,
        name: "Remaining.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const localUploadBackendDocumentIds = {
    [viewerDocumentId]: backendDocumentId,
  };

  assert.deepEqual(
    createWorkspacePreferencesFromViewerState({
      currentPageByDocument: {
        [viewerDocumentId]: 8,
        [remainingDocumentId]: 3,
      },
      projectDocuments,
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
        getViewerState: () => openViewerState,
      }),
      viewerState: openViewerState,
    }),
    {
      openDocumentIds: [backendDocumentId, remainingDocumentId],
      activeDocumentId: backendDocumentId,
      pageByDocumentId: {
        [backendDocumentId]: 8,
        [remainingDocumentId]: 3,
      },
    },
  );

  assert.deepEqual(
    createWorkspacePreferencesFromViewerState({
      currentPageByDocument: {
        [remainingDocumentId]: 3,
      },
      projectDocuments,
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
        getViewerState: () => ({
          activeDocumentId: remainingDocumentId,
          openDocumentIds: [remainingDocumentId],
          documents: {
            [remainingDocumentId]: openViewerState.documents[remainingDocumentId],
          },
        }),
      }),
      viewerState: {
        activeDocumentId: remainingDocumentId,
        openDocumentIds: [remainingDocumentId],
        documents: {
          [remainingDocumentId]: openViewerState.documents[remainingDocumentId],
        },
      },
    }),
    {
      openDocumentIds: [remainingDocumentId],
      activeDocumentId: remainingDocumentId,
      pageByDocumentId: {
        [remainingDocumentId]: 3,
      },
    },
  );
});

test("unresolved local preview IDs are excluded from workspace preferences", () => {
  const backendDocumentId = "backend-doc";
  const localViewerDocumentId = "local-viewer-doc";
  const viewerState: ViewerState = {
    activeDocumentId: localViewerDocumentId,
    openDocumentIds: [localViewerDocumentId, backendDocumentId],
    documents: {
      [localViewerDocumentId]: createLocalUploadViewerDocumentSnapshot({
        viewerId: localViewerDocumentId,
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      [backendDocumentId]: createProjectViewerDocumentSnapshot({
        id: backendDocumentId,
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  assert.deepEqual(
    createWorkspacePreferencesFromViewerState({
      currentPageByDocument: {
        [backendDocumentId]: 4,
        [localViewerDocumentId]: 7,
      },
      projectDocuments: [documentFixture(backendDocumentId)],
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({}),
        getViewerState: () => viewerState,
      }),
      viewerState,
    }),
    {
      openDocumentIds: [backendDocumentId],
      activeDocumentId: backendDocumentId,
      pageByDocumentId: {
        [backendDocumentId]: 4,
      },
    },
  );
});
