import "@/test/dom-test-setup";

import test, { beforeEach } from "node:test";
import assert from "node:assert/strict";

import {
  filterProjectWorkspaceDocuments,
  migrateWorkspaceState,
  normalizeWorkspaceState,
  normalizeProjectWorkspaceState,
  partializeWorkspaceState,
  type PersistedProjectWorkspaceState,
  projectWorkspaceContentEquals,
  pruneWorkspaceProjectsState,
  useWorkspaceStateStore,
} from "@/lib/workspace/state-store";

const PROJECT_WORKSPACE = {
  openDocumentIds: ["doc-1"],
  activeDocumentId: "doc-1",
  pageByDocumentId: { "doc-1": 3 },
  updatedAt: "2026-01-01T00:00:00.000Z",
};
const WORKSPACE_STORAGE_KEY = "math-reader:workspace-state";

beforeEach(() => {
  window.localStorage.removeItem(WORKSPACE_STORAGE_KEY);
  useWorkspaceStateStore.setState({
    activeProjectId: null,
    projects: {},
  });
});

function seedProjectWorkspace(
  projectId: string,
  workspace: PersistedProjectWorkspaceState,
) {
  useWorkspaceStateStore.setState((state) => ({
    projects: {
      ...state.projects,
      [projectId]: workspace,
    },
  }));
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
          .syncProjectWorkspacePreferences(projectId, PROJECT_WORKSPACE),
      /Project workspace ID is required/,
    );
    assert.throws(
      () => useWorkspaceStateStore.getState().removeProjectWorkspace(projectId),
      /Project workspace ID is required/,
    );
    assert.throws(
      () =>
        useWorkspaceStateStore
          .getState()
          .setProjectOpenDocumentIds(projectId, ["doc-1"]),
      /Project workspace ID is required/,
    );
    assert.throws(
      () =>
        useWorkspaceStateStore
          .getState()
          .setProjectActiveDocumentId(projectId, "doc-1"),
      /Project workspace ID is required/,
    );
    assert.throws(
      () =>
        useWorkspaceStateStore
          .getState()
          .setProjectDocumentPage(projectId, "doc-1", 2),
      /Project workspace ID is required/,
    );
    assert.throws(
      () =>
        useWorkspaceStateStore
          .getState()
          .clearProjectDocumentPage(projectId, "doc-1"),
      /Project workspace ID is required/,
    );
  }
});

test("single document preference actions reject blank document IDs", () => {
  const store = useWorkspaceStateStore.getState();

  assert.throws(
    () => store.setProjectActiveDocumentId("project-1", " "),
    /Workspace document ID is required/,
  );
  assert.throws(
    () => store.setProjectDocumentPage("project-1", " ", 2),
    /Workspace document ID is required/,
  );
  assert.throws(
    () => store.clearProjectDocumentPage("project-1", " "),
    /Workspace document ID is required/,
  );
});

test("scoped workspace mutators trim valid project IDs", () => {
  useWorkspaceStateStore.setState({ activeProjectId: "project-1" });
  useWorkspaceStateStore
    .getState()
    .syncProjectWorkspacePreferences(" project-1 ", PROJECT_WORKSPACE);

  const workspace = useWorkspaceStateStore.getState().projects["project-1"];
  assert.deepEqual(workspace?.openDocumentIds, ["doc-1"]);
  assert.equal(workspace?.activeDocumentId, "doc-1");
  assert.deepEqual(workspace?.pageByDocumentId, { "doc-1": 3 });

  useWorkspaceStateStore.getState().removeProjectWorkspace(" project-1 ");

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {});
  assert.equal(useWorkspaceStateStore.getState().activeProjectId, "project-1");
});

test("project workspace removal deletes only the requested entry", () => {
  const otherWorkspace = {
    ...PROJECT_WORKSPACE,
    activeDocumentId: "doc-2",
    openDocumentIds: ["doc-2"],
    pageByDocumentId: { "doc-2": 8 },
  };
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {
      "project-1": PROJECT_WORKSPACE,
      "project-2": otherWorkspace,
    },
  });

  useWorkspaceStateStore.getState().removeProjectWorkspace("project-1");

  const state = useWorkspaceStateStore.getState();
  assert.equal(state.activeProjectId, "project-1");
  assert.deepEqual(state.projects, { "project-2": otherWorkspace });
  assert.equal(state.projects["project-2"], otherWorkspace);
});

test("missing project workspace removal preserves identity and publishes no update", () => {
  seedProjectWorkspace("project-1", PROJECT_WORKSPACE);
  const stateBeforeRemoval = useWorkspaceStateStore.getState();
  const projectsBeforeRemoval = stateBeforeRemoval.projects;
  let updateCount = 0;
  const unsubscribe = useWorkspaceStateStore.subscribe(() => {
    updateCount += 1;
  });

  try {
    stateBeforeRemoval.removeProjectWorkspace("project-missing");
  } finally {
    unsubscribe();
  }

  const stateAfterRemoval = useWorkspaceStateStore.getState();
  assert.equal(stateAfterRemoval, stateBeforeRemoval);
  assert.equal(stateAfterRemoval.projects, projectsBeforeRemoval);
  assert.equal(updateCount, 0);
});

test("workspace store exposes one project removal action", () => {
  const store = useWorkspaceStateStore.getState();

  assert.equal(typeof store.removeProjectWorkspace, "function");
  assert.equal("clearProjectWorkspace" in store, false);
});

test("project workspace preference sync normalizes candidates and avoids timestamp churn", () => {
  const store = useWorkspaceStateStore.getState();

  store.syncProjectWorkspacePreferences("project-1", {
    openDocumentIds: [" doc-2 ", null, "", "doc-2", "doc-3"],
    activeDocumentId: "doc-missing",
    pageByDocumentId: {
      " doc-2 ": 4,
      "doc-3": 5,
      "doc-stale": 7,
      "doc-invalid": 0,
    },
  });

  const firstWorkspace =
    useWorkspaceStateStore.getState().projects["project-1"];
  assert.deepEqual(firstWorkspace?.openDocumentIds, ["doc-2", "doc-3"]);
  assert.equal(firstWorkspace?.activeDocumentId, "doc-2");
  assert.deepEqual(firstWorkspace?.pageByDocumentId, {
    "doc-2": 4,
    "doc-3": 5,
  });
  assert.notEqual(firstWorkspace?.updatedAt, "");

  const updatedAt = firstWorkspace?.updatedAt;
  store.syncProjectWorkspacePreferences("project-1", {
    openDocumentIds: ["doc-2", "doc-3"],
    activeDocumentId: "doc-2",
    pageByDocumentId: {
      "doc-2": 4,
      "doc-3": 5,
    },
  });

  assert.equal(
    useWorkspaceStateStore.getState().projects["project-1"]?.updatedAt,
    updatedAt,
  );

  store.syncProjectWorkspacePreferences("project-1", {
    openDocumentIds: [],
    activeDocumentId: "doc-2",
    pageByDocumentId: {
      "doc-2": 4,
    },
  });

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {});
});

test("project open document preferences normalize ids and prune dependent state", () => {
  const store = useWorkspaceStateStore.getState();
  seedProjectWorkspace("project-1", {
    openDocumentIds: ["doc-1", "doc-2"],
    activeDocumentId: "doc-2",
    pageByDocumentId: { "doc-1": 4, "doc-2": 5 },
    updatedAt: "2026-01-01T00:00:00.000Z",
  });

  store.setProjectOpenDocumentIds(" project-1 ", [
    " doc-2 ",
    "",
    "doc-2",
    "doc-3",
  ]);

  const firstWorkspace =
    useWorkspaceStateStore.getState().projects["project-1"];
  assert.deepEqual(firstWorkspace?.openDocumentIds, ["doc-2", "doc-3"]);
  assert.equal(firstWorkspace?.activeDocumentId, "doc-2");
  assert.deepEqual(firstWorkspace?.pageByDocumentId, { "doc-2": 5 });
  assert.notEqual(firstWorkspace?.updatedAt, "2026-01-01T00:00:00.000Z");

  store.setProjectOpenDocumentIds("project-1", ["doc-3"]);

  const secondWorkspace =
    useWorkspaceStateStore.getState().projects["project-1"];
  assert.deepEqual(secondWorkspace?.openDocumentIds, ["doc-3"]);
  assert.equal(secondWorkspace?.activeDocumentId, "doc-3");
  assert.deepEqual(secondWorkspace?.pageByDocumentId, {});

  store.setProjectOpenDocumentIds("project-1", []);

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {});
});

test("project active document preference only selects already-open documents", () => {
  const store = useWorkspaceStateStore.getState();
  seedProjectWorkspace("project-1", {
    openDocumentIds: ["doc-1", "doc-2"],
    activeDocumentId: "doc-1",
    pageByDocumentId: {},
    updatedAt: "2026-01-01T00:00:00.000Z",
  });

  store.setProjectActiveDocumentId("project-1", " doc-2 ");
  assert.equal(
    useWorkspaceStateStore.getState().projects["project-1"]?.activeDocumentId,
    "doc-2",
  );

  store.setProjectActiveDocumentId("project-1", "doc-missing");
  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"]?.openDocumentIds,
    ["doc-1", "doc-2"],
  );
  assert.equal(
    useWorkspaceStateStore.getState().projects["project-1"]?.activeDocumentId,
    null,
  );

  store.setProjectActiveDocumentId("project-missing", "doc-1");

  assert.equal(
    useWorkspaceStateStore.getState().projects["project-missing"],
    undefined,
  );
});

test("project page preferences only apply to open documents and valid pages", () => {
  const store = useWorkspaceStateStore.getState();
  seedProjectWorkspace("project-1", {
    openDocumentIds: ["doc-1"],
    activeDocumentId: "doc-1",
    pageByDocumentId: {},
    updatedAt: "2026-01-01T00:00:00.000Z",
  });

  store.setProjectDocumentPage("project-1", " doc-1 ", 4);

  const firstWorkspace =
    useWorkspaceStateStore.getState().projects["project-1"];
  assert.deepEqual(firstWorkspace?.pageByDocumentId, { "doc-1": 4 });
  assert.notEqual(firstWorkspace?.updatedAt, "2026-01-01T00:00:00.000Z");

  store.setProjectDocumentPage("project-1", "doc-1", 0);
  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"]?.pageByDocumentId,
    { "doc-1": 4 },
  );

  const updatedAt =
    useWorkspaceStateStore.getState().projects["project-1"]?.updatedAt;
  store.setProjectDocumentPage("project-1", "doc-missing", 7);
  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"]?.openDocumentIds,
    ["doc-1"],
  );
  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"]?.pageByDocumentId,
    { "doc-1": 4 },
  );
  assert.equal(
    useWorkspaceStateStore.getState().projects["project-1"]?.updatedAt,
    updatedAt,
  );

  store.clearProjectDocumentPage("project-1", " doc-1 ");
  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"]?.pageByDocumentId,
    {},
  );

  store.setProjectDocumentPage("project-missing", "doc-1", 2);

  assert.equal(
    useWorkspaceStateStore.getState().projects["project-missing"],
    undefined,
  );
});

test("active project can still be cleared with null", () => {
  useWorkspaceStateStore.getState().setActiveProjectId(" project-1 ");

  assert.equal(useWorkspaceStateStore.getState().activeProjectId, "project-1");

  useWorkspaceStateStore.getState().setActiveProjectId(null);

  assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
});

test("setting the same active project is idempotent", () => {
  useWorkspaceStateStore.getState().setActiveProjectId("project-1");
  const state = useWorkspaceStateStore.getState();

  state.setActiveProjectId("project-1");

  assert.equal(useWorkspaceStateStore.getState(), state);
});

test("project pruning removes stale entries without changing preference", () => {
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

  assert.equal(pruned.activeProjectId, "project-2");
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
  state.syncProjectWorkspacePreferences("project-1", PROJECT_WORKSPACE);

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

test("persist rehydration normalizes old and malformed store payloads", async () => {
  window.localStorage.setItem(
    WORKSPACE_STORAGE_KEY,
    JSON.stringify({
      state: {
        activeProjectId: " project-old ",
        projects: {
          " project-old ": {
            activeDocumentId: " doc-active ",
            openDocumentIds: [" doc-active ", "", "doc-missing"],
            pageByDocumentId: {
              " doc-active ": 4,
              "doc-missing": 0,
            },
            updatedAt: "2026-07-26T12:00:00.000Z",
          },
        },
      },
      version: 1,
    }),
  );

  await useWorkspaceStateStore.persist.rehydrate();
  assert.deepEqual(
    partializeWorkspaceState(useWorkspaceStateStore.getState()),
    {
      activeProjectId: "project-old",
      projects: {
        "project-old": {
          activeDocumentId: "doc-active",
          openDocumentIds: ["doc-active", "doc-missing"],
          pageByDocumentId: { "doc-active": 4 },
          updatedAt: "2026-07-26T12:00:00.000Z",
        },
      },
    },
  );

  window.localStorage.setItem(
    WORKSPACE_STORAGE_KEY,
    JSON.stringify({ state: ["not", "a", "workspace"], version: 0 }),
  );
  await useWorkspaceStateStore.persist.rehydrate();
  assert.deepEqual(
    partializeWorkspaceState(useWorkspaceStateStore.getState()),
    { activeProjectId: null, projects: {} },
  );
});

test("empty workspace updates do not create persisted project entries", () => {
  const store = useWorkspaceStateStore.getState();

  store.syncProjectWorkspacePreferences("project-empty", {
    openDocumentIds: [],
    activeDocumentId: null,
    pageByDocumentId: {},
  });

  assert.deepEqual(useWorkspaceStateStore.getState().projects, {});
});
