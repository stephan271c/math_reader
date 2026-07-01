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
import { createWorkspacePreferencesFromViewerState } from "@/sections/pdf-viewer/workspace/use-workspace-persistence";

test("workspace preferences record pages only for backend project documents", () => {
  const viewerState: ViewerState = {
    activeDocumentId: "failed-local-preview",
    openDocumentIds: [
      "failed-local-preview",
      "backend-doc",
      "local-viewer-doc",
    ],
    documents: {
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
      "failed-local-preview": createLocalUploadViewerDocumentSnapshot({
        viewerId: "failed-local-preview",
        name: "Failed Local.pdf",
        status: "error",
        error: "Upload failed",
      }),
      "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
        viewerId: "local-viewer-doc",
        name: "Uploaded Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const localUploadBackendDocumentIds = {
    "local-viewer-doc": "uploaded-backend-doc",
  };
  const preferences = createWorkspacePreferencesFromViewerState({
    currentPageByDocument: {
      "backend-doc": 3,
      "failed-local-preview": 7,
      "local-viewer-doc": 6,
    },
    projectDocuments: [
      documentFixture("backend-doc"),
      documentFixture("uploaded-backend-doc"),
    ],
    viewerIdentity: createViewerIdentityTestResolver({
      getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
      getViewerState: () => viewerState,
    }),
    viewerState,
  });

  assert.deepEqual(preferences.openDocumentIds, [
    "backend-doc",
    "uploaded-backend-doc",
  ]);
  assert.equal(preferences.activeDocumentId, "backend-doc");
  assert.deepEqual(preferences.pageByDocumentId, {
    "backend-doc": 3,
    "uploaded-backend-doc": 6,
  });
});
