import test from "node:test";
import assert from "node:assert/strict";

import {
  activeViewerDocumentSnapshot,
  backendDocumentIdForViewerDocument,
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  isBackendDocumentOpen,
  isPersistableViewerDocument,
  openViewerDocumentIdForBackendId,
  openViewerDocumentIdsForBackendId,
  type ViewerState,
  viewerDocumentMatchesBackendDocumentId,
} from "@/lib/pdf/viewer-state";

test("activeViewerDocumentSnapshot returns null without an active document", () => {
  assert.equal(activeViewerDocumentSnapshot(createViewerState()), null);
});

test("activeViewerDocumentSnapshot returns the active document snapshot", () => {
  const document = createProjectViewerDocumentSnapshot({
    id: "doc-1",
    name: "Paper",
    status: "loaded",
    error: null,
  });
  const state: ViewerState = {
    activeDocumentId: "doc-1",
    documents: {
      "doc-1": document,
    },
    openDocumentIds: ["doc-1"],
  };

  assert.equal(activeViewerDocumentSnapshot(state), document);
});

test("activeViewerDocumentSnapshot throws when the active snapshot is missing", () => {
  assert.throws(
    () =>
      activeViewerDocumentSnapshot({
        activeDocumentId: "doc-1",
        documents: {},
      }),
    {
      message:
        'Viewer state invariant violated: active document "doc-1" has no document snapshot.',
    },
  );
});

test("canonical constructors create project-backed and local viewer sessions", () => {
  const project = createProjectViewerDocumentSnapshot({
    id: "backend-doc",
    name: "Project.pdf",
    status: "loaded",
    error: null,
  });
  const local = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-uploading",
    name: "Uploading.pdf",
    status: "loaded",
    error: null,
  });

  assert.equal(project.source, "project");
  assert.equal(project.id, "backend-doc");
  assert.equal("backendDocumentId" in project, false);
  assert.equal("upload" in project, false);
  assert.equal(local.source, "local-upload");
  assert.equal("backendDocumentId" in local, false);
  assert.equal("upload" in local, false);
});

test("project viewer documents use their one id as backend identity", () => {
  const project = createProjectViewerDocumentSnapshot({
    id: "backend-doc",
    name: "Project.pdf",
    status: "loaded",
    error: null,
  });

  assert.equal(
    backendDocumentIdForViewerDocument(project, {
      localUploadBackendDocumentIds: { "backend-doc": "other-backend-doc" },
    }),
    "backend-doc",
  );
});

test("local viewer documents resolve through external backend associations", () => {
  const state: ViewerState = {
    activeDocumentId: null,
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
    openDocumentIds: ["viewer-temp"],
  };
  const lookup = {
    localUploadBackendDocumentIds: {
      "viewer-temp": "backend-doc",
    },
  };

  assert.equal(
    backendDocumentIdForViewerDocument(state.documents["viewer-temp"]),
    null,
  );
  assert.equal(
    backendDocumentIdForViewerId(state, "viewer-temp", lookup),
    "backend-doc",
  );
  assert.deepEqual(
    openViewerDocumentIdsForBackendId(state, "backend-doc", lookup),
    ["viewer-temp"],
  );
  assert.equal(
    openViewerDocumentIdForBackendId(state, "backend-doc", lookup),
    "viewer-temp",
  );
  assert.equal(isBackendDocumentOpen(state, "backend-doc", lookup), true);
  assert.equal(
    viewerDocumentMatchesBackendDocumentId(
      state,
      "viewer-temp",
      "backend-doc",
      lookup,
    ),
    true,
  );
  assert.equal(
    isPersistableViewerDocument(state.documents["viewer-temp"]),
    false,
  );
  assert.equal(
    isPersistableViewerDocument(state.documents["viewer-temp"], lookup),
    true,
  );
});

test("local viewer documents without backend associations are not backend documents", () => {
  const state: ViewerState = {
    activeDocumentId: null,
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
    openDocumentIds: ["viewer-temp"],
  };

  assert.equal(backendDocumentIdForViewerId(state, "viewer-temp"), null);
  assert.equal(openViewerDocumentIdForBackendId(state, "backend-doc"), null);
  assert.equal(
    isPersistableViewerDocument(state.documents["viewer-temp"]),
    false,
  );
});

test("manager load snapshots preserve viewer session identity", () => {
  const existing = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-temp",
    name: "Local.pdf",
    status: "loaded",
    error: null,
  });

  const preserved = createViewerDocumentFromLoadSnapshot(
    {
      id: "viewer-temp",
      name: "Manager.pdf",
      status: "error",
      error: "Render failed.",
    },
    existing,
  );

  assert.equal(preserved.id, "viewer-temp");
  assert.equal(preserved.name, "Manager.pdf");
  assert.equal(preserved.status, "error");
  assert.equal(preserved.source, "local-upload");
  assert.equal(
    backendDocumentIdForViewerDocument(preserved, {
      localUploadBackendDocumentIds: { "viewer-temp": "backend-doc" },
    }),
    "backend-doc",
  );
});
