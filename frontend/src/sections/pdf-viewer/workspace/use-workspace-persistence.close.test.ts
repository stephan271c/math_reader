import assert from "node:assert/strict";
import { test } from "node:test";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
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

  assert.deepEqual(
    createWorkspacePreferencesFromViewerState({
      currentPageByDocument: {
        [viewerDocumentId]: 8,
        [remainingDocumentId]: 3,
      },
      localUploadBackendDocumentIds: {
        [viewerDocumentId]: backendDocumentId,
      },
      projectDocuments,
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
      localUploadBackendDocumentIds: {
        [viewerDocumentId]: backendDocumentId,
      },
      projectDocuments,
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
