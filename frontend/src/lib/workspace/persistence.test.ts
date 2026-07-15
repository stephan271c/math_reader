import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import {
  createThreadWorkspacePayloadFromViewerState,
  threadWorkspaceStateWithSchemaVersion,
} from "@/lib/workspace/thread-state";

function documentFixture(id: string, title: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: title,
    project_ids: ["project-1"],
    status: "indexed",
    title,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

test("workspace preferences persist only backend project documents", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1", "failed-local", "doc-2"],
    activeDocumentId: "temp-1",
    documents: {
      "doc-2": createProjectViewerDocumentSnapshot({
        id: "doc-2",
        status: "loaded",
        error: null,
      }),
      "failed-local": createLocalUploadViewerDocumentSnapshot({
        viewerId: "failed-local",
        status: "loaded",
        error: null,
      }),
      "temp-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "temp-1",
        status: "loaded",
        error: null,
      }),
    },
  };
  const localUploadBackendDocumentIds = {
    "temp-1": "doc-1",
  };
  const preferences = createThreadWorkspacePayloadFromViewerState({
    currentPageByDocument: {
      "temp-1": 6,
      "doc-2": 9,
      "failed-local": 4,
    },
    projectDocuments: [
      documentFixture("doc-1", "One.pdf"),
      documentFixture("doc-2", "Two.pdf"),
    ],
    viewerIdentity: createViewerIdentityTestResolver({
      getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
      getViewerState: () => viewerState,
    }),
    viewerState,
  });

  assert.deepEqual(preferences.openDocumentIds, ["doc-1", "doc-2"]);
  assert.equal(preferences.activeDocumentId, "doc-1");
  assert.deepEqual(preferences.pageByDocumentId, {
    "doc-1": 6,
    "doc-2": 9,
  });

  const closedLocalPreviewState: ViewerState = {
    activeDocumentId: "doc-2",
    openDocumentIds: ["doc-2"],
    documents: {
      "doc-2": viewerState.documents["doc-2"],
    },
  };
  assert.deepEqual(
    createThreadWorkspacePayloadFromViewerState({
      currentPageByDocument: { "doc-2": 9 },
      projectDocuments: [
        documentFixture("doc-1", "One.pdf"),
        documentFixture("doc-2", "Two.pdf"),
      ],
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
        getViewerState: () => closedLocalPreviewState,
      }),
      viewerState: closedLocalPreviewState,
    }),
    {
      activeDocumentId: "doc-2",
      openDocumentIds: ["doc-2"],
      pageByDocumentId: { "doc-2": 9 },
    },
  );
});

test("workspace preferences fall back active document when resolved active is invalid", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["doc-1"],
    activeDocumentId: "local-only",
    documents: {
      "doc-1": createProjectViewerDocumentSnapshot({
        id: "doc-1",
        status: "loaded",
        error: null,
      }),
    },
  };
  const preferences = createThreadWorkspacePayloadFromViewerState({
    currentPageByDocument: {},
    projectDocuments: [documentFixture("doc-1", "One.pdf")],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
    viewerState,
  });

  assert.equal(preferences.activeDocumentId, "doc-1");
});

test("thread workspace contract adds its schema version", () => {
  const payload = {
    activeDocumentId: "doc-2",
    openDocumentIds: ["doc-1", "doc-2"],
    pageByDocumentId: {
      "doc-2": 9,
      "doc-1": 6,
    },
  };

  assert.deepEqual(threadWorkspaceStateWithSchemaVersion(payload), {
    ...payload,
    schemaVersion: 1,
  });
});
