import test, { beforeEach } from "node:test";
import assert from "node:assert/strict";

import {
  type LocalUploadDraft,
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
    transientHighlightsByDocument: {},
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
      () =>
        useWorkspaceStateStore.getState().removeProjectWorkspace(projectId),
      /Project workspace ID is required/,
    );
    assert.throws(
      () =>
        useWorkspaceStateStore.getState().clearProjectWorkspace(projectId),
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
  state.upsertLocalUpload({
    tempId: "temp-1",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    status: "uploading",
  });
  state.setTransientHighlights("doc-1", [
    {
      contents: "selection",
      id: "highlight-1",
      pageIndex: 0,
      rect: {
        origin: { x: 0, y: 0 },
        size: { height: 1, width: 1 },
      },
      segmentRects: [],
    },
  ]);

  assert.deepEqual(
    Object.keys(partializeWorkspaceState(useWorkspaceStateStore.getState())),
    ["activeProjectId", "projects"],
  );
});

test("persist migration normalizes version 1 workspace payloads", () => {
  const migrated = migrateWorkspaceState(
    {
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
    },
  );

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

test("direct document actions preserve workspace invariants", () => {
  const store = useWorkspaceStateStore.getState();

  store.openDocument(" project-1 ", " doc-1 ");
  store.openDocument("project-1", "doc-1");
  store.openDocument("project-1", "doc-2");
  store.setPage("project-1", "doc-1", 4);
  store.setPage("project-1", "doc-2", 0);

  assert.deepEqual(useWorkspaceStateStore.getState().projects["project-1"], {
    openDocumentIds: ["doc-1", "doc-2"],
    activeDocumentId: "doc-2",
    pageByDocumentId: { "doc-1": 4 },
    updatedAt: useWorkspaceStateStore.getState().projects["project-1"]
      ?.updatedAt,
  });

  store.setOpenDocuments("project-1", [" doc-2 ", "doc-2", "doc-3"], "doc-9");
  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"]?.openDocumentIds,
    ["doc-2", "doc-3"],
  );
  assert.equal(
    useWorkspaceStateStore.getState().projects["project-1"]?.activeDocumentId,
    "doc-2",
  );
  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"]?.pageByDocumentId,
    {},
  );
});

test("close document clears dependent transient state atomically", () => {
  const store = useWorkspaceStateStore.getState();
  store.setProjectWorkspace("project-1", {
    openDocumentIds: ["doc-1", "doc-2"],
    activeDocumentId: "doc-1",
    pageByDocumentId: { "doc-1": 4, "doc-2": 5 },
    updatedAt: "2026-01-01T00:00:00.000Z",
  });
  store.setPendingSelection(pendingSelectionFixture());
  store.upsertLocalUpload({
    tempId: "viewer-1",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    status: "synced",
    backendDocumentId: "doc-1",
  });
  store.setTransientHighlights("doc-1", [
    {
      contents: "selection",
      id: "highlight-1",
      pageIndex: 0,
      rect: {
        origin: { x: 0, y: 0 },
        size: { height: 1, width: 1 },
      },
      segmentRects: [],
    },
  ]);

  store.closeDocument("project-1", "doc-1");
  const state = useWorkspaceStateStore.getState();

  assert.deepEqual(state.projects["project-1"]?.openDocumentIds, ["doc-2"]);
  assert.equal(state.projects["project-1"]?.activeDocumentId, "doc-2");
  assert.deepEqual(state.projects["project-1"]?.pageByDocumentId, {
    "doc-2": 5,
  });
  assert.equal(state.pendingSelection, null);
  assert.deepEqual(state.localUploadsById, {});
  assert.deepEqual(state.transientHighlightsByDocument, {});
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
  assert.equal(useWorkspaceStateStore.getState().pendingSelection, secondSelection);

  store.clearPendingSelectionForDocument({ viewerDocumentId: "other" });
  assert.equal(useWorkspaceStateStore.getState().pendingSelection, secondSelection);

  store.clearPendingSelectionForDocument({ backendDocumentId: "doc-1" });
  assert.equal(useWorkspaceStateStore.getState().pendingSelection, null);
});

test("local upload metadata actions retain transient retry file objects", () => {
  const file = localFile();
  const draft: LocalUploadDraft = {
    tempId: " temp-1 ",
    projectId: " project-1 ",
    attemptId: "attempt-1",
    fileName: "Local.pdf",
    file,
    status: "uploading",
  };
  const store = useWorkspaceStateStore.getState();

  store.upsertLocalUpload(draft);
  store.setLocalUploadStatus("temp-1", {
    backendDocumentId: "doc-1",
    status: "synced",
  });

  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {
    "temp-1": {
      ...draft,
      tempId: "temp-1",
      projectId: "project-1",
      attemptId: "attempt-1",
      backendDocumentId: "doc-1",
      file,
      status: "synced",
    },
  });

  store.clearLocalUploads(" project-1 ");
  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {});
});

test("active project changes reset transient workspace state", () => {
  const store = useWorkspaceStateStore.getState();
  store.setActiveProjectId("project-1");
  store.setPendingSelection(pendingSelectionFixture());
  store.upsertLocalUpload({
    tempId: "temp-1",
    attemptId: "attempt-1",
    projectId: "project-1",
    fileName: "Local.pdf",
    file: localFile(),
    status: "uploading",
  });
  store.setTransientHighlights("doc-1", []);

  store.setActiveProjectId("project-2");

  assert.equal(useWorkspaceStateStore.getState().pendingSelection, null);
  assert.deepEqual(useWorkspaceStateStore.getState().localUploadsById, {});
  assert.deepEqual(
    useWorkspaceStateStore.getState().transientHighlightsByDocument,
    {},
  );
});
