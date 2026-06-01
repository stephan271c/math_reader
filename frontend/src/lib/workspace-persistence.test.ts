import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentRead } from "./backend-api";
import { createWorkspaceSnapshotFromViewerState } from "@/providers/pdf-viewer/use-workspace-persistence";

function documentFixture(id: string, title: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    content_type: "application/pdf",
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

test("workspace snapshot persists only backend project documents", () => {
  const snapshot = createWorkspaceSnapshotFromViewerState({
    currentPageByDocument: {
      "temp-1": 6,
      "doc-2": 9,
      "failed-local": 4,
    },
    projectDocuments: [
      documentFixture("doc-1", "One.pdf"),
      documentFixture("doc-2", "Two.pdf"),
    ],
    resolveDocumentId: (viewerId) =>
      viewerId === "temp-1" ? "doc-1" : viewerId,
    viewerState: {
      openDocumentIds: ["temp-1", "failed-local", "doc-2"],
      activeDocumentId: "temp-1",
      documents: {},
    },
  });

  assert.deepEqual(snapshot.openDocumentIds, ["doc-1", "doc-2"]);
  assert.equal(snapshot.activeDocumentId, "doc-1");
  assert.deepEqual(snapshot.pageByDocumentId, {
    "doc-1": 6,
    "doc-2": 9,
  });
});

test("workspace snapshot falls back active document when resolved active is invalid", () => {
  const snapshot = createWorkspaceSnapshotFromViewerState({
    currentPageByDocument: {},
    projectDocuments: [documentFixture("doc-1", "One.pdf")],
    resolveDocumentId: (viewerId) => viewerId,
    viewerState: {
      openDocumentIds: ["doc-1"],
      activeDocumentId: "local-only",
      documents: {},
    },
  });

  assert.equal(snapshot.activeDocumentId, "doc-1");
});
