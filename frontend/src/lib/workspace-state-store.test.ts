import test, { beforeEach } from "node:test";
import assert from "node:assert/strict";

import {
  filterProjectWorkspaceDocuments,
  migrateWorkspaceState,
  normalizeWorkspaceState,
  normalizeProjectWorkspaceState,
  partializeWorkspaceState,
  projectWorkspaceContentEquals,
  pruneWorkspaceProjectsState,
  useWorkspaceStateStore,
} from "./workspace-state-store";
import { createPendingSelection, type PendingSelection } from "./chat-scope";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
} from "./pdf-viewer-state";

const PROJECT_WORKSPACE = {
  openDocumentIds: ["doc-1"],
  activeDocumentId: "doc-1",
  pageByDocumentId: { "doc-1": 3 },
  updatedAt: "2026-01-01T00:00:00.000Z",
};

beforeEach(() => {
  useWorkspaceStateStore.setState({
    activeProjectId: null,
    currentPageByDocument: {},
    localUploadsById: {},
    pendingSelection: null,
    projects: {},
    viewerState: {
      openDocumentIds: [],
      activeDocumentId: null,
      documents: {},
    },
  });
});

function localFile(name = "Local.pdf"): File {
  return new File(["pdf"], name, { type: "application/pdf" });
}

function pendingSelectionFixture(
  identity: PendingSelection["identity"] = {
    type: "backend",
    backendDocumentId: "doc-1",
    viewerDocumentId: "viewer-1",
  },
): PendingSelection {
  return createPendingSelection({
    identity,
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
      },
    ],
    text: "Selected text",
  });
}

test("workspace migration handles missing or invalid state", () => {
  assert.deepEqual(normalizeWorkspaceState(null), {
    activeProjectId: null,
    projects: {},
  });
  assert.deepEqual(normalizeWorkspaceState("bad"), {
    activeProjectId: null,
    projects: {},
  });
});

test("workspace migration trims valid project IDs and drops blank project keys", () => {
  assert.deepEqual(
    normalizeWorkspaceState({
      activeProjectId: " project-1 ",
      projects: {
        " project-1 ": PROJECT_WORKSPACE,
        "": PROJECT_WORKSPACE,
        "   ": PROJECT_WORKSPACE,
      },
    }),
    {
      activeProjectId: "project-1",
      projects: {
        "project-1": PROJECT_WORKSPACE,
      },
    },
  );
});

test("workspace state drops invalid page numbers", () => {
  assert.deepEqual(
    normalizeProjectWorkspaceState({
      openDocumentIds: ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"],
      pageByDocumentId: {
        "doc-1": 3,
        "doc-2": 0,
        "doc-3": -1,
        "doc-4": Number.NaN,
        "doc-5": Number.POSITIVE_INFINITY,
      },
    }).pageByDocumentId,
    { "doc-1": 3 },
  );
});

test("workspace state drops page numbers for documents that are not open", () => {
  assert.deepEqual(
    normalizeProjectWorkspaceState({
      openDocumentIds: ["doc-1"],
      pageByDocumentId: {
        "doc-1": 3,
        "doc-stale": 8,
      },
    }).pageByDocumentId,
    { "doc-1": 3 },
  );
});

test("scoped workspace mutators reject blank project IDs", () => {
  for (const projectId of ["", "   "]) {
    assert.throws(
      () =>
        useWorkspaceStateStore
          .getState()
          .setProjectWorkspace(projectId, PROJECT_WORKSPACE),
      /Project workspace ID is required/,
    );
    assert.throws(
      () =>
        useWorkspaceStateStore
          .getState()
          .patchProjectWorkspace(projectId, PROJECT_WORKSPACE),
      /Project workspace ID is required/,
    );
    assert.throws(
      () => useWorkspaceStateStore.getState().removeProjectWorkspace(projectId),
      /Project workspace ID is required/,
    );
    assert.throws(
      () => useWorkspaceStateStore.getState().clearProjectWorkspace(projectId),
      /Project workspace ID is required/,
    );
  }
});

test("scoped workspace mutators trim valid project IDs", () => {
  useWorkspaceStateStore
    .getState()
    .setProjectWorkspace(" project-1 ", PROJECT_WORKSPACE);

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {
    "project-1": PROJECT_WORKSPACE,
  });

  useWorkspaceStateStore.getState().patchProjectWorkspace(" project-1 ", {
    activeDocumentId: null,
  });

  assert.equal(
    useWorkspaceStateStore.getState().projects["project-1"]?.activeDocumentId,
    null,
  );

  useWorkspaceStateStore.getState().removeProjectWorkspace(" project-1 ");

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {});
});

test("active project can still be cleared with null", () => {
  useWorkspaceStateStore.getState().setActiveProjectId(" project-1 ");

  assert.equal(useWorkspaceStateStore.getState().activeProjectId, "project-1");

  useWorkspaceStateStore.getState().setActiveProjectId(null);

  assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
});

test("project pruning removes stale project entries", () => {
  const pruned = pruneWorkspaceProjectsState(
    {
      activeProjectId: "project-2",
      projects: {
        "project-1": {
          openDocumentIds: [],
          activeDocumentId: null,
          pageByDocumentId: {},
          updatedAt: "2026-01-01T00:00:00.000Z",
        },
        "project-2": {
          openDocumentIds: [],
          activeDocumentId: null,
          pageByDocumentId: {},
          updatedAt: "2026-01-02T00:00:00.000Z",
        },
      },
    },
    ["project-1"],
  );

  assert.equal(pruned.activeProjectId, null);
  assert.deepEqual(Object.keys(pruned.projects), ["project-1"]);
});

test("document filtering drops stale documents and pages", () => {
  const filtered = filterProjectWorkspaceDocuments(
    {
      openDocumentIds: ["doc-1", "doc-stale", "doc-2"],
      activeDocumentId: "doc-2",
      pageByDocumentId: {
        "doc-1": 4,
        "doc-stale": 7,
        "doc-2": 5,
      },
      updatedAt: "2026-01-01T00:00:00.000Z",
    },
    ["doc-1", "doc-2"],
  );

  assert.deepEqual(filtered.openDocumentIds, ["doc-1", "doc-2"]);
  assert.equal(filtered.activeDocumentId, "doc-2");
  assert.deepEqual(filtered.pageByDocumentId, {
    "doc-1": 4,
    "doc-2": 5,
  });
});

test("document filtering falls back when active document is stale", () => {
  const filtered = filterProjectWorkspaceDocuments(
    {
      openDocumentIds: ["doc-stale", "doc-1", "doc-2"],
      activeDocumentId: "doc-stale",
      pageByDocumentId: {},
      updatedAt: "2026-01-01T00:00:00.000Z",
    },
    ["doc-1", "doc-2"],
  );

  assert.deepEqual(filtered.openDocumentIds, ["doc-1", "doc-2"]);
  assert.equal(filtered.activeDocumentId, "doc-1");
});

test("workspace content equality ignores timestamp-only persistence churn", () => {
  assert.equal(
    projectWorkspaceContentEquals(
      {
        activeDocumentId: "doc-2",
        openDocumentIds: ["doc-1", "doc-2"],
        pageByDocumentId: { "doc-1": 4 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
      {
        activeDocumentId: "doc-2",
        openDocumentIds: ["doc-1", "doc-2"],
        pageByDocumentId: { "doc-1": 4 },
        updatedAt: "2026-01-02T00:00:00.000Z",
      },
    ),
    true,
  );
});

test("persist partialize allowlists only persisted workspace fields", () => {
  const state = useWorkspaceStateStore.getState();
  state.setActiveProjectId("project-1");
  state.setProjectWorkspace("project-1", PROJECT_WORKSPACE);
  state.setPendingSelection(pendingSelectionFixture());
  state.openLocalUploadDocument({
    viewerDocumentId: "temp-1",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    openDocumentIds: ["temp-1"],
  });

  assert.deepEqual(
    Object.keys(partializeWorkspaceState(useWorkspaceStateStore.getState())),
    ["activeProjectId", "projects"],
  );
});

test("persist migration normalizes version 1 workspace payloads", () => {
  const migrated = migrateWorkspaceState({
    activeProjectId: " project-1 ",
    projects: {
      " project-1 ": {
        openDocumentIds: [" doc-1 ", "doc-1", "", "doc-2"],
        activeDocumentId: " doc-stale ",
        pageByDocumentId: {
          " doc-1 ": 3,
          "doc-2": 0,
          "doc-stale": 7,
        },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
      " ": PROJECT_WORKSPACE,
    },
  });

  assert.deepEqual(migrated, {
    activeProjectId: "project-1",
    projects: {
      "project-1": {
        openDocumentIds: ["doc-1", "doc-2"],
        activeDocumentId: null,
        pageByDocumentId: { "doc-1": 3 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
});

test("close document clears dependent transient state by viewer and backend identity", () => {
  const store = useWorkspaceStateStore.getState();
  store.setProjectWorkspace("project-1", {
    openDocumentIds: ["doc-1", "doc-2"],
    activeDocumentId: "doc-1",
    pageByDocumentId: { "doc-1": 4, "doc-2": 5 },
    updatedAt: "2026-01-01T00:00:00.000Z",
  });
  store.setPendingSelection(pendingSelectionFixture());
  store.setViewerDocumentOrder(["viewer-1", "doc-2"]);
  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-1",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    openDocumentIds: ["viewer-1", "doc-2"],
  });
  store.completeLocalUploadAttempt({
    viewerDocumentId: "viewer-1",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    backendDocumentId: "doc-1",
  });
  store.setDocumentCurrentPage("viewer-1", 4);

  store.cleanupClosedViewerDocument({
    projectId: "project-1",
    viewerDocumentId: "viewer-1",
    backendDocumentId: "doc-1",
  });
  const state = useWorkspaceStateStore.getState();

  assert.deepEqual(state.projects["project-1"]?.openDocumentIds, ["doc-2"]);
  assert.equal(state.projects["project-1"]?.activeDocumentId, "doc-2");
  assert.deepEqual(state.projects["project-1"]?.pageByDocumentId, {
    "doc-2": 5,
  });
  assert.equal(state.pendingSelection, null);
  assert.deepEqual(state.localUploadsById, {});
  assert.deepEqual(state.currentPageByDocument, {});
  assert.equal(state.viewerState.documents["viewer-1"], undefined);
});

test("opening viewer document snapshot does not publish open ids without snapshots", () => {
  const store = useWorkspaceStateStore.getState();
  const observedOpenIds: string[][] = [];
  const unsubscribe = useWorkspaceStateStore.subscribe((state) => {
    observedOpenIds.push(state.viewerState.openDocumentIds);
    for (const documentId of state.viewerState.openDocumentIds) {
      assert.ok(
        state.viewerState.documents[documentId],
        `Expected open viewer document "${documentId}" to have a snapshot`,
      );
    }
  });

  try {
    store.openViewerDocumentSnapshot(
      createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loading",
        error: null,
      }),
      ["backend-doc"],
    );
    store.openViewerDocumentSnapshot(
      createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loading",
        error: null,
        upload: { status: "uploading", attemptId: "attempt-1" },
      }),
      ["backend-doc", "viewer-temp"],
    );
  } finally {
    unsubscribe();
  }

  const state = useWorkspaceStateStore.getState().viewerState;
  assert.deepEqual(observedOpenIds, [
    ["backend-doc"],
    ["backend-doc", "viewer-temp"],
  ]);
  assert.deepEqual(state.openDocumentIds, ["backend-doc", "viewer-temp"]);
  assert.equal(state.documents["backend-doc"]?.source, "project");
  assert.equal(state.documents["viewer-temp"]?.source, "local-upload");
});

test("pending selection action supports functional updates and identity clearing", () => {
  const store = useWorkspaceStateStore.getState();
  const firstSelection = pendingSelectionFixture({
    type: "viewer",
    viewerDocumentId: "viewer-1",
  });
  const secondSelection = pendingSelectionFixture();

  store.setPendingSelection(firstSelection);
  store.setPendingSelection((current) =>
    current?.identity.viewerDocumentId === "viewer-1"
      ? secondSelection
      : current,
  );
  assert.equal(
    useWorkspaceStateStore.getState().pendingSelection,
    secondSelection,
  );

  store.clearPendingSelectionForDocument({ viewerDocumentId: "other" });
  assert.equal(
    useWorkspaceStateStore.getState().pendingSelection,
    secondSelection,
  );

  store.clearPendingSelectionForDocument({ backendDocumentId: "doc-1" });
  assert.equal(useWorkspaceStateStore.getState().pendingSelection, null);
});

test("guarded local upload actions retain retry file objects", () => {
  const file = localFile();
  const store = useWorkspaceStateStore.getState();

  store.openLocalUploadDocument({
    viewerDocumentId: " temp-1 ",
    projectId: " project-1 ",
    attemptId: "attempt-1",
    fileName: "Local.pdf",
    file,
    openDocumentIds: [" temp-1 "],
  });
  const result = store.completeLocalUploadAttempt({
    viewerDocumentId: "temp-1",
    attemptId: "attempt-1",
    projectId: " project-1 ",
    fileName: "Local.pdf",
    backendDocumentId: "doc-1",
  });

  assert.deepEqual(result, { applied: true, backendDocumentId: "doc-1" });
  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {
    "temp-1": {
      tempId: "temp-1",
      projectId: "project-1",
      fileName: "Local.pdf",
      file,
    },
  });

  assert.throws(
    () => store.clearLocalUploadsForProject(" "),
    /Project workspace ID is required/,
  );

  store.clearLocalUploadsForProject(" project-1 ");
  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {});
});

test("local upload open failure marks current viewer document load as errored", () => {
  const file = localFile();
  const store = useWorkspaceStateStore.getState();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
    openDocumentIds: ["viewer-temp"],
  });

  const result = store.failLocalUploadOpenAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    message: "Viewer rejected local PDF",
  });

  const state = useWorkspaceStateStore.getState();
  const document = state.viewerState.documents["viewer-temp"];
  assert.deepEqual(result, { applied: true });
  assert.ok(document);
  assert.equal(document.source, "local-upload");
  assert.equal(document.status, "error");
  assert.equal(document.error, "Viewer rejected local PDF");
  if (
    document.source !== "local-upload" ||
    document.upload.status !== "error"
  ) {
    throw new Error("Expected local upload error");
  }
  assert.equal(document.upload.message, "Viewer rejected local PDF");
  assert.deepEqual(state.localUploadsById["viewer-temp"], {
    tempId: "viewer-temp",
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
  });
});

test("local upload open failure does not recreate missing viewer snapshots", () => {
  const file = localFile();
  const store = useWorkspaceStateStore.getState();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
    openDocumentIds: ["viewer-temp"],
  });
  store.replaceViewerSnapshotFromAdapter({
    openDocumentIds: [],
    activeDocumentId: null,
    documents: {},
  });

  const result = store.failLocalUploadOpenAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    message: "Viewer rejected local PDF",
  });

  const state = useWorkspaceStateStore.getState();
  assert.deepEqual(result, { applied: false });
  assert.equal(state.viewerState.documents["viewer-temp"], undefined);
  assert.deepEqual(state.localUploadsById["viewer-temp"], {
    tempId: "viewer-temp",
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
  });
});

test("local upload completion applies from viewer attempt without a draft", () => {
  const store = useWorkspaceStateStore.getState();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    openDocumentIds: ["viewer-temp"],
  });
  store.clearAllLocalUploads();

  const result = store.completeLocalUploadAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    backendDocumentId: "backend-doc",
  });

  const state = useWorkspaceStateStore.getState();
  const document = state.viewerState.documents["viewer-temp"];
  assert.deepEqual(result, {
    applied: true,
    backendDocumentId: "backend-doc",
  });
  assert.deepEqual(state.localUploadsById, {});
  assert.equal(document?.source, "local-upload");
  assert.equal(document?.upload.status, "synced");
  assert.equal(
    document?.source === "local-upload" && document.upload.status === "synced"
      ? document.upload.backendDocumentId
      : null,
    "backend-doc",
  );
});

test("local upload failure applies from viewer attempt without a draft", () => {
  const store = useWorkspaceStateStore.getState();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    openDocumentIds: ["viewer-temp"],
  });
  store.clearAllLocalUploads();

  const result = store.failLocalUploadAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    message: "Upload failed.",
  });

  const state = useWorkspaceStateStore.getState();
  const document = state.viewerState.documents["viewer-temp"];
  assert.deepEqual(result, { applied: true });
  assert.deepEqual(state.localUploadsById, {});
  assert.equal(document?.source, "local-upload");
  assert.equal(document?.upload.status, "error");
  assert.equal(
    document?.source === "local-upload" && document.upload.status === "error"
      ? document.upload.message
      : null,
    "Upload failed.",
  );
});

test("guarded local upload completion refuses stale viewer attempts", () => {
  const store = useWorkspaceStateStore.getState();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-current",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    openDocumentIds: ["viewer-temp"],
  });

  const result = store.completeLocalUploadAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-stale",
    projectId: "project-1",
    fileName: "Local.pdf",
    backendDocumentId: "backend-doc",
  });

  assert.deepEqual(result, { applied: false });
  assert.equal(
    useWorkspaceStateStore.getState().viewerState.documents["viewer-temp"]
      ?.upload.status,
    "uploading",
  );
});

test("guarded local upload failure refuses stale viewer attempts", () => {
  const store = useWorkspaceStateStore.getState();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-current",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    openDocumentIds: ["viewer-temp"],
  });

  const result = store.failLocalUploadAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-stale",
    projectId: "project-1",
    fileName: "Local.pdf",
    message: "Upload failed.",
  });

  assert.deepEqual(result, { applied: false });
  assert.equal(
    useWorkspaceStateStore.getState().viewerState.documents["viewer-temp"]
      ?.upload.status,
    "uploading",
  );
});

test("guarded local upload completion refuses stale terminal viewer state", () => {
  const store = useWorkspaceStateStore.getState();
  const file = localFile();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
    openDocumentIds: ["viewer-temp"],
  });
  store.failLocalUploadAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    message: "Upload failed.",
  });

  const result = store.completeLocalUploadAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    backendDocumentId: "backend-doc",
  });

  assert.deepEqual(result, { applied: false });
  assert.equal(
    useWorkspaceStateStore.getState().viewerState.documents["viewer-temp"]
      ?.upload.status,
    "error",
  );
});

test("guarded local upload completion refuses missing viewer snapshots", () => {
  const store = useWorkspaceStateStore.getState();
  const file = localFile();

  store.openLocalUploadDocument({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
    openDocumentIds: ["viewer-temp"],
  });
  store.replaceViewerSnapshotFromAdapter({
    activeDocumentId: null,
    documents: {},
    openDocumentIds: [],
  });

  const result = store.completeLocalUploadAttempt({
    viewerDocumentId: "viewer-temp",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    backendDocumentId: "backend-doc",
  });

  const state = useWorkspaceStateStore.getState();
  assert.deepEqual(result, { applied: false });
  assert.equal(state.viewerState.documents["viewer-temp"], undefined);
  assert.deepEqual(state.localUploadsById["viewer-temp"], {
    tempId: "viewer-temp",
    projectId: "project-1",
    fileName: "Local.pdf",
    file,
  });
});

test("empty workspace updates do not create persisted project entries", () => {
  const store = useWorkspaceStateStore.getState();

  store.setProjectWorkspace("project-empty", {
    openDocumentIds: [],
    activeDocumentId: null,
    pageByDocumentId: {},
    updatedAt: "2026-01-01T00:00:00.000Z",
  });

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {});

  store.setProjectWorkspace("project-1", PROJECT_WORKSPACE);
  store.clearProjectWorkspace("project-1");

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {});
});

test("active project changes reset transient workspace state", () => {
  const store = useWorkspaceStateStore.getState();
  store.setActiveProjectId("project-1");
  store.setPendingSelection(pendingSelectionFixture());
  store.openLocalUploadDocument({
    viewerDocumentId: "temp-1",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    openDocumentIds: ["temp-1"],
  });
  store.upsertViewerDocumentSnapshot(
    createProjectViewerDocumentSnapshot({
      id: "doc-1",
      name: "Backend.pdf",
      status: "loaded",
      error: null,
    }),
  );

  store.setActiveProjectId("project-2");

  assert.equal(useWorkspaceStateStore.getState().pendingSelection, null);
  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {});
  assert.deepEqual(useWorkspaceStateStore.getState().viewerState.documents, {});
});
