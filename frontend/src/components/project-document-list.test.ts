import assert from "node:assert/strict";
import { test } from "node:test";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { getLocalViewerDocuments } from "./navigation/project-document-list-contracts";

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    content_type: "application/pdf",
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

test("getLocalViewerDocuments returns open local documents with snapshots", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "temp-1": {
        id: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        uploadStatus: "uploading",
      },
    },
  };

  assert.deepEqual(
    getLocalViewerDocuments({
      projectDocuments: [],
      resolveDocumentId: (id) => id,
      viewerState,
    }),
    [viewerState.documents["temp-1"]],
  );
});

test("getLocalViewerDocuments surfaces missing local document snapshots", () => {
  assert.throws(
    () =>
      getLocalViewerDocuments({
        projectDocuments: [],
        resolveDocumentId: (id) => id,
        viewerState: {
          openDocumentIds: ["temp-1"],
          activeDocumentId: "temp-1",
          documents: {},
        },
      }),
    /Viewer state invariant violated: open document "temp-1" has no document snapshot\./,
  );
});

test("getLocalViewerDocuments surfaces missing project document snapshots", () => {
  assert.throws(
    () =>
      getLocalViewerDocuments({
        projectDocuments: [documentFixture("doc-1")],
        resolveDocumentId: (id) => id,
        viewerState: {
          openDocumentIds: ["doc-1"],
          activeDocumentId: "doc-1",
          documents: {},
        },
      }),
    /Viewer state invariant violated: open document "doc-1" has no document snapshot\./,
  );
});

test("getLocalViewerDocuments excludes project documents from local cards", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["doc-1", "temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "doc-1": {
        id: "doc-1",
        name: "Project.pdf",
        status: "loaded",
        error: null,
      },
      "temp-1": {
        id: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      },
    },
  };

  assert.deepEqual(
    getLocalViewerDocuments({
      projectDocuments: [documentFixture("doc-1")],
      resolveDocumentId: (id) => id,
      viewerState,
    }),
    [viewerState.documents["temp-1"]],
  );
});
