import assert from "node:assert/strict";
import { test } from "node:test";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
} from "@/lib/pdf-viewer-state";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import { createWorkspacePreferencesFromViewerState } from "@/sections/pdf-viewer/workspace/use-workspace-persistence";

test("workspace preferences record pages only for backend project documents", () => {
  const preferences = createWorkspacePreferencesFromViewerState({
    currentPageByDocument: {
      "backend-doc": 3,
      "failed-local-preview": 7,
      "local-viewer-doc": 6,
    },
    localUploadBackendDocumentIds: {
      "local-viewer-doc": "uploaded-backend-doc",
    },
    projectDocuments: [
      documentFixture("backend-doc"),
      documentFixture("uploaded-backend-doc"),
    ],
    viewerState: {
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
    },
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
