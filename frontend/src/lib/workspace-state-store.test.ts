import test, { beforeEach } from "node:test";
import assert from "node:assert/strict";

import {
  filterProjectWorkspaceDocuments,
  normalizeWorkspaceState,
  normalizeProjectWorkspaceState,
  projectWorkspaceContentEquals,
  pruneWorkspaceProjectsState,
  useWorkspaceStateStore,
} from "./workspace-state-store";

const PROJECT_WORKSPACE = {
  openDocumentIds: ["doc-1"],
  activeDocumentId: "doc-1",
  pageByDocumentId: { "doc-1": 3 },
  updatedAt: "2026-01-01T00:00:00.000Z",
};

beforeEach(() => {
  useWorkspaceStateStore.setState({
    activeProjectId: null,
    projects: {},
  });
});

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
