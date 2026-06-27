import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import {
  PROJECT_TRANSITION_RESET_ORDER,
  initialProjectSessionState,
  planProjectTransition,
  projectTokenOwnsProject,
  projectSessionReducer,
  projectTokensEqual,
} from "@/providers/Project";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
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

function loadedProjectState(
  projects: ProjectRead[],
  activeProjectId: string,
  projectSourceKey = "api-a",
) {
  return planProjectTransition(initialProjectSessionState, {
    type: "restore-from-query",
    requestedProjectId: activeProjectId,
    projectSourceKey,
    projects,
  }).state;
}

test("project session active selection owns document state reset", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const selectedProjectOne = loadedProjectState(
    [projectOne, projectTwo],
    "project-1",
  );
  const loadingProjectOneDocuments = projectSessionReducer(selectedProjectOne, {
    type: "documentsLoading",
    loadGeneration: 1,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });
  const transition = planProjectTransition(loadingProjectOneDocuments, {
    type: "switch-project",
    projectId: "project-2",
  });
  const selectedProjectTwo = transition.state;

  assert.equal(selectedProjectTwo.activeProjectId, "project-2");
  assert.deepEqual(selectedProjectTwo.projectDocuments.documents, []);
  assert.equal(selectedProjectTwo.projectDocuments.projectId, "project-2");
  assert.equal(selectedProjectTwo.projectDocuments.status, "idle");
  assert.deepEqual(transition.effects.resetOperations, {
    chatState: true,
    threadState: true,
    viewerState: true,
  });
  assert.equal(transition.effects.refreshDocuments, true);
});

test("project transition reset order names provider ownership", () => {
  assert.deepEqual(
    [...PROJECT_TRANSITION_RESET_ORDER],
    ["threadState", "viewerState", "chatState"],
  );
});

test("project ownership token helpers compare ownership narrowly", () => {
  const token = { projectId: "project-1", revision: 1 };
  const emptyToken = { projectId: "", revision: 1 };

  assert.equal(
    projectTokensEqual(token, { projectId: "project-1", revision: 1 }),
    true,
  );
  assert.equal(
    projectTokensEqual(token, { projectId: "project-1", revision: 2 }),
    false,
  );
  assert.equal(
    projectTokensEqual(token, { projectId: "project-2", revision: 1 }),
    false,
  );
  assert.equal(projectTokensEqual(null, null), false);
  assert.equal(projectTokenOwnsProject(token, "project-1"), true);
  assert.equal(projectTokenOwnsProject(token, "project-2"), false);
  assert.equal(projectTokenOwnsProject(emptyToken, ""), true);
  assert.equal(projectTokenOwnsProject(emptyToken, "project-1"), false);
});

test("project session creates and selects active project atomically", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const created = planProjectTransition(
    loadedProjectState([projectOne], "project-1"),
    {
      type: "create-active-project",
      project: projectTwo,
      projectSourceKey: "api-a",
    },
    { resetScopedQuery: true, updateUrl: true },
  ).state;

  assert.deepEqual(created.projects, [projectTwo, projectOne]);
  assert.equal(created.activeProjectId, "project-2");
  assert.equal(created.projectDocuments.projectId, "project-2");
  assert.equal(created.projectDocuments.status, "idle");
});

test("project session deletes active project and selects fallback atomically", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const transition = planProjectTransition(
    loadedProjectState([projectOne, projectTwo], "project-1"),
    {
      type: "delete-project",
      projectId: "project-1",
      projectSourceKey: "api-a",
    },
    { resetScopedQuery: true, updateUrl: true },
  );
  const deleted = transition.state;

  assert.deepEqual(deleted.projects, [projectTwo]);
  assert.equal(deleted.activeProjectId, "project-2");
  assert.equal(deleted.projectDocuments.projectId, "project-2");
  assert.equal(deleted.projectDocuments.status, "idle");
  assert.deepEqual(transition.effects.removeWorkspaceProjectIds, ["project-1"]);
  assert.equal(transition.effects.resetScopedQuery, true);
});

test("project session deletes inactive project without changing active project", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const transition = planProjectTransition(
    loadedProjectState([projectOne, projectTwo], "project-1"),
    {
      type: "delete-project",
      projectId: "project-2",
      projectSourceKey: "api-a",
    },
    { resetScopedQuery: true, updateUrl: true },
  );
  const deleted = transition.state;

  assert.deepEqual(deleted.projects, [projectOne]);
  assert.equal(deleted.activeProjectId, "project-1");
  assert.equal(deleted.projectDocuments.projectId, "project-1");
  assert.deepEqual(transition.effects.resetOperations, {
    chatState: false,
    threadState: false,
    viewerState: false,
  });
  assert.deepEqual(transition.effects.removeWorkspaceProjectIds, ["project-2"]);
  assert.equal(transition.effects.updateUrl, false);
});

test("project session deletes last active project into empty project state", () => {
  const projectOne = projectFixture("project-1");
  const deleted = planProjectTransition(
    loadedProjectState([projectOne], "project-1"),
    {
      type: "delete-project",
      projectId: "project-1",
      projectSourceKey: "api-a",
    },
  ).state;

  assert.deepEqual(deleted.projects, []);
  assert.equal(deleted.activeProjectId, "");
  assert.equal(deleted.projectDocuments.projectId, "");
  assert.equal(deleted.projectDocuments.status, "ready");
});

test("project session switches project through normalized transition", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const switched = planProjectTransition(
    loadedProjectState([projectOne, projectTwo], "project-1"),
    {
      type: "switch-project",
      projectId: "project-2",
    },
  ).state;

  assert.equal(switched.activeProjectId, "project-2");
  assert.equal(switched.projectDocuments.projectId, "project-2");
});

test("project session restores valid query project atomically", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const restored = planProjectTransition(initialProjectSessionState, {
    type: "restore-from-query",
    requestedProjectId: "project-2",
    projectSourceKey: "api-a",
    projects: [projectOne, projectTwo],
  }).state;

  assert.equal(restored.activeProjectId, "project-2");
  assert.equal(restored.projectDocuments.projectId, "project-2");
});

test("project session keeps persisted workspace restore through source loading without query project", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const persistedActiveProjectId = "project-2";
  const sourceLoading = planProjectTransition(initialProjectSessionState, {
    type: "project-source-loading",
    projectSourceKey: "api-a",
  });

  assert.equal(sourceLoading.effects.persistWorkspace, false);

  const restored = planProjectTransition(
    sourceLoading.state,
    {
      type: "restore-from-workspace",
      requestedProjectId: persistedActiveProjectId,
      projectSourceKey: "api-a",
      projects: [projectOne, projectTwo],
    },
    { updateUrl: true },
  );

  assert.equal(restored.state.activeProjectId, persistedActiveProjectId);
  assert.equal(
    restored.state.projectDocuments.projectId,
    persistedActiveProjectId,
  );
  assert.equal(restored.effects.updateUrl, true);
  assert.equal(restored.effects.persistWorkspace, true);
});

test("project session accepts current-source project list after source loading changes ownership", () => {
  const projectOne = projectFixture("project-1");
  const loaded = loadedProjectState([projectOne], "project-1", "api-a");
  const readyWithApiADocuments = projectSessionReducer(loaded, {
    type: "documentsLoaded",
    documents: [documentFixture("api-a-doc")],
    loadGeneration: 0,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  const sourceLoading = planProjectTransition(readyWithApiADocuments, {
    type: "project-source-loading",
    projectSourceKey: "api-b",
  });

  assert.equal(sourceLoading.state.activeProjectId, "project-1");
  assert.equal(sourceLoading.state.projectSourceKey, "api-b");
  assert.deepEqual(sourceLoading.state.projectDocuments.documents, []);
  assert.equal(sourceLoading.state.projectDocuments.projectId, "project-1");
  assert.equal(sourceLoading.state.projectDocuments.status, "idle");
  assert.equal(sourceLoading.effects.projectChanged, false);
  assert.equal(sourceLoading.effects.projectSourceChanged, true);
  assert.equal(sourceLoading.effects.refreshDocuments, true);
  assert.equal(sourceLoading.effects.resetScopedQuery, true);
  assert.deepEqual(sourceLoading.effects.resetOperations, {
    chatState: true,
    threadState: true,
    viewerState: true,
  });

  const transition = planProjectTransition(sourceLoading.state, {
    type: "restore-from-query",
    requestedProjectId: "project-1",
    projectSourceKey: "api-b",
    projects: [projectOne],
  });

  assert.equal(transition.state.activeProjectId, "project-1");
  assert.equal(transition.state.projectSourceKey, "api-b");
  assert.deepEqual(transition.state.projects, [projectOne]);
  assert.equal(transition.state.projectsLoading, false);
  assert.equal(transition.state.projectDocuments.projectId, "project-1");
  assert.equal(transition.state.projectDocuments.status, "idle");
  assert.equal(transition.effects.projectChanged, false);
  assert.equal(transition.effects.projectSourceChanged, false);
  assert.equal(transition.effects.refreshDocuments, false);
  assert.equal(transition.effects.resetScopedQuery, false);
  assert.deepEqual(transition.effects.resetOperations, {
    chatState: false,
    threadState: false,
    viewerState: false,
  });
});

test("project session rejects stale project list restore completions after source change", () => {
  const projectOne = projectFixture("project-1");
  const staleProject = projectFixture("old-source-project");
  const nextSourceLoading = planProjectTransition(
    loadedProjectState([projectOne], "project-1", "api-a"),
    {
      type: "project-source-loading",
      projectSourceKey: "api-b",
    },
  ).state;

  for (const restoreType of [
    "restore-from-query",
    "restore-from-workspace",
  ] as const) {
    const transition = planProjectTransition(nextSourceLoading, {
      type: restoreType,
      requestedProjectId: "old-source-project",
      projectSourceKey: "api-a",
      projects: [staleProject],
    });

    assert.equal(transition.state, nextSourceLoading);
    assert.deepEqual(transition.state.projects, [projectOne]);
    assert.equal(transition.state.activeProjectId, "project-1");
    assert.equal(transition.state.projectSourceKey, "api-b");
    assert.equal(transition.effects.projectContextChanged, false);
    assert.equal(transition.effects.updateUrl, false);
    assert.equal(transition.effects.validWorkspaceProjectIds, null);
  }
});

test("project session rejects old same-project source document refresh after source change", () => {
  const projectOne = projectFixture("project-1");
  const loaded = loadedProjectState([projectOne], "project-1", "api-a");
  const loadingFromApiA = projectSessionReducer(loaded, {
    type: "documentsLoading",
    loadGeneration: 1,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });
  const transition = planProjectTransition(loadingFromApiA, {
    type: "project-source-loading",
    projectSourceKey: "api-b",
  });

  const staleLoaded = projectSessionReducer(transition.state, {
    type: "documentsLoaded",
    documents: [documentFixture("api-a-late-doc")],
    loadGeneration: 1,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  assert.equal(staleLoaded, transition.state);
  assert.equal(staleLoaded.projectSourceKey, "api-b");
  assert.equal(staleLoaded.projectDocuments.projectSourceKey, "api-b");
  assert.deepEqual(staleLoaded.projectDocuments.documents, []);
  assert.equal(staleLoaded.projectDocuments.status, "idle");
});

test("project session invalidates source ownership as soon as source loading starts", () => {
  const projectOne = projectFixture("project-1");
  const loaded = loadedProjectState([projectOne], "project-1", "api-a");
  const existingDocuments = [documentFixture("api-a-doc")];
  const readyFromApiA = projectSessionReducer(loaded, {
    type: "documentsLoaded",
    documents: existingDocuments,
    loadGeneration: 0,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  const transition = planProjectTransition(readyFromApiA, {
    type: "project-source-loading",
    projectSourceKey: "api-b",
  });

  assert.equal(transition.state.activeProjectId, "project-1");
  assert.equal(transition.state.projectSourceKey, "api-b");
  assert.equal(transition.state.projectsLoading, true);
  assert.deepEqual(transition.state.projectDocuments.documents, []);
  assert.equal(transition.state.projectDocuments.projectId, "project-1");
  assert.equal(transition.state.projectDocuments.projectSourceKey, "api-b");
  assert.equal(transition.effects.projectSourceChanged, true);
  assert.equal(transition.effects.projectContextChanged, true);
  assert.equal(transition.effects.refreshDocuments, true);
  assert.deepEqual(transition.effects.resetOperations, {
    chatState: true,
    threadState: true,
    viewerState: true,
  });

  const staleLoaded = projectSessionReducer(transition.state, {
    type: "documentsLoaded",
    documents: [documentFixture("api-a-late-doc")],
    loadGeneration: 0,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  assert.equal(staleLoaded, transition.state);
});

test("project session rejects old-source project load failures after source change", () => {
  const projectOne = projectFixture("project-1");
  const loaded = loadedProjectState([projectOne], "project-1", "api-a");
  const nextSourceLoading = planProjectTransition(loaded, {
    type: "project-source-loading",
    projectSourceKey: "api-b",
  }).state;

  const staleFailure = projectSessionReducer(nextSourceLoading, {
    type: "projectsLoadFailed",
    error: new Error("api-a failed late"),
    projectSourceKey: "api-a",
  });

  assert.equal(staleFailure, nextSourceLoading);
  assert.equal(staleFailure.projectSourceKey, "api-b");
  assert.equal(staleFailure.projectsLoading, true);

  const currentFailure = projectSessionReducer(nextSourceLoading, {
    type: "projectsLoadFailed",
    error: new Error("api-b failed"),
    projectSourceKey: "api-b",
  });

  assert.equal(currentFailure.projectsLoading, false);
});

test("project session rejects old-source project create completion after source change", () => {
  const projectOne = projectFixture("project-1");
  const oldSourceProject = projectFixture("old-source-project");
  const nextSourceLoading = planProjectTransition(
    loadedProjectState([projectOne], "project-1", "api-a"),
    {
      type: "project-source-loading",
      projectSourceKey: "api-b",
    },
  ).state;

  const transition = planProjectTransition(
    nextSourceLoading,
    {
      type: "create-active-project",
      project: oldSourceProject,
      projectSourceKey: "api-a",
    },
    { resetScopedQuery: true, updateUrl: true },
  );

  assert.equal(transition.state, nextSourceLoading);
  assert.deepEqual(transition.state.projects, [projectOne]);
  assert.equal(transition.state.activeProjectId, "project-1");
  assert.equal(transition.state.projectSourceKey, "api-b");
  assert.equal(transition.effects.projectContextChanged, false);
  assert.equal(transition.effects.updateUrl, false);
});

test("project session rejects old-source project rename completion after source change", () => {
  const projectOne = projectFixture("project-1");
  const nextSourceLoading = planProjectTransition(
    loadedProjectState([projectOne], "project-1", "api-a"),
    {
      type: "project-source-loading",
      projectSourceKey: "api-b",
    },
  ).state;

  const staleRenamed = projectSessionReducer(nextSourceLoading, {
    type: "projectRenamed",
    project: { ...projectOne, name: "old source name" },
    projectSourceKey: "api-a",
  });

  assert.equal(staleRenamed, nextSourceLoading);
  assert.deepEqual(staleRenamed.projects, [projectOne]);
  assert.equal(staleRenamed.projectSourceKey, "api-b");

  const currentRenamed = projectSessionReducer(nextSourceLoading, {
    type: "projectRenamed",
    project: { ...projectOne, name: "current source name" },
    projectSourceKey: "api-b",
  });

  assert.equal(currentRenamed.projects[0]?.name, "current source name");
});

test("project session rejects old-source project delete completion after source change", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const nextSourceLoading = planProjectTransition(
    loadedProjectState([projectOne, projectTwo], "project-1", "api-a"),
    {
      type: "project-source-loading",
      projectSourceKey: "api-b",
    },
  ).state;

  const transition = planProjectTransition(
    nextSourceLoading,
    {
      type: "delete-project",
      projectId: "project-1",
      projectSourceKey: "api-a",
    },
    { resetScopedQuery: true, updateUrl: true },
  );

  assert.equal(transition.state, nextSourceLoading);
  assert.deepEqual(transition.state.projects, [projectOne, projectTwo]);
  assert.equal(transition.state.activeProjectId, "project-1");
  assert.equal(transition.state.projectSourceKey, "api-b");
  assert.deepEqual(transition.effects.removeWorkspaceProjectIds, []);
  assert.equal(transition.effects.updateUrl, false);
});

test("project session accepts silent document refresh success for the owned generation", () => {
  const projectOne = projectFixture("project-1");
  const loaded = loadedProjectState([projectOne], "project-1", "api-a");
  const existingDocuments = [documentFixture("existing-doc")];
  const refreshedDocuments = [documentFixture("refreshed-doc")];
  const readyAtGeneration = projectSessionReducer(
    projectSessionReducer(loaded, {
      type: "documentsLoading",
      loadGeneration: 3,
      projectId: "project-1",
      projectSourceKey: "api-a",
    }),
    {
      type: "documentsLoaded",
      documents: existingDocuments,
      loadGeneration: 3,
      projectId: "project-1",
      projectSourceKey: "api-a",
    },
  );

  const silentRefreshStarted = projectSessionReducer(readyAtGeneration, {
    type: "documentsRefreshStarted",
    loadGeneration: 4,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  assert.deepEqual(
    silentRefreshStarted.projectDocuments.documents,
    existingDocuments,
  );
  assert.equal(silentRefreshStarted.projectDocuments.status, "ready");
  assert.equal(silentRefreshStarted.projectDocuments.loadGeneration, 4);

  const refreshed = projectSessionReducer(silentRefreshStarted, {
    type: "documentsLoaded",
    documents: refreshedDocuments,
    loadGeneration: 4,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  assert.deepEqual(refreshed.projectDocuments.documents, refreshedDocuments);
  assert.equal(refreshed.projectDocuments.status, "ready");
});

test("project session preserves ready documents when silent refresh fails", () => {
  const projectOne = projectFixture("project-1");
  const loaded = loadedProjectState([projectOne], "project-1", "api-a");
  const existingDocuments = [documentFixture("existing-doc")];
  const readyAtGeneration = projectSessionReducer(
    projectSessionReducer(loaded, {
      type: "documentsLoading",
      loadGeneration: 3,
      projectId: "project-1",
      projectSourceKey: "api-a",
    }),
    {
      type: "documentsLoaded",
      documents: existingDocuments,
      loadGeneration: 3,
      projectId: "project-1",
      projectSourceKey: "api-a",
    },
  );
  const silentRefreshStarted = projectSessionReducer(readyAtGeneration, {
    type: "documentsRefreshStarted",
    loadGeneration: 4,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  const failed = projectSessionReducer(silentRefreshStarted, {
    type: "documentsRefreshFailed",
    error: new Error("refresh failed"),
    loadGeneration: 4,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  assert.equal(failed, silentRefreshStarted);
  assert.deepEqual(failed.projectDocuments.documents, existingDocuments);
  assert.equal(failed.projectDocuments.status, "ready");
  assert.equal(failed.projectDocuments.error, null);
});

test("project session rejects stale silent refresh failures", () => {
  const projectOne = projectFixture("project-1");
  const loaded = loadedProjectState([projectOne], "project-1", "api-a");
  const existingDocuments = [documentFixture("existing-doc")];
  const silentRefreshStarted = projectSessionReducer(
    projectSessionReducer(
      projectSessionReducer(loaded, {
        type: "documentsLoading",
        loadGeneration: 3,
        projectId: "project-1",
        projectSourceKey: "api-a",
      }),
      {
        type: "documentsLoaded",
        documents: existingDocuments,
        loadGeneration: 3,
        projectId: "project-1",
        projectSourceKey: "api-a",
      },
    ),
    {
      type: "documentsRefreshStarted",
      loadGeneration: 4,
      projectId: "project-1",
      projectSourceKey: "api-a",
    },
  );

  const staleFailure = projectSessionReducer(silentRefreshStarted, {
    type: "documentsRefreshFailed",
    error: new Error("stale refresh failed"),
    loadGeneration: 3,
    projectId: "project-1",
    projectSourceKey: "api-a",
  });

  assert.equal(staleFailure, silentRefreshStarted);
  assert.deepEqual(staleFailure.projectDocuments.documents, existingDocuments);
  assert.equal(staleFailure.projectDocuments.status, "ready");
});

test("project session keeps scoped query during initial restore hydration", () => {
  const projectOne = projectFixture("project-1");
  const transition = planProjectTransition(initialProjectSessionState, {
    type: "restore-from-query",
    requestedProjectId: "project-1",
    projectSourceKey: "api-a",
    projects: [projectOne],
  });

  assert.equal(transition.effects.projectSourceChanged, true);
  assert.equal(transition.effects.resetScopedQuery, false);
});

test("project session normalizes invalid query project to a valid project", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const restored = planProjectTransition(initialProjectSessionState, {
    type: "restore-from-query",
    requestedProjectId: "missing-project",
    projectSourceKey: "api-a",
    projects: [projectOne, projectTwo],
  }).state;

  assert.equal(restored.activeProjectId, "project-1");
  assert.equal(restored.projectDocuments.projectId, "project-1");
});

test("project session normalizes empty query project to first project", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const restored = planProjectTransition(initialProjectSessionState, {
    type: "restore-from-query",
    requestedProjectId: "",
    projectSourceKey: "api-a",
    projects: [projectOne, projectTwo],
  }).state;

  assert.equal(restored.activeProjectId, "project-1");
  assert.equal(restored.projectDocuments.projectId, "project-1");
});

test("project session normalizes empty active transition to first project", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const restored = planProjectTransition(
    loadedProjectState([projectOne, projectTwo], "project-2"),
    {
      type: "switch-project",
      projectId: "",
    },
  ).state;

  assert.equal(restored.activeProjectId, "project-1");
  assert.equal(restored.projectDocuments.projectId, "project-1");
});

test("project session restores valid workspace project atomically", () => {
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const transition = planProjectTransition(initialProjectSessionState, {
    type: "restore-from-workspace",
    requestedProjectId: "project-2",
    projectSourceKey: "api-a",
    projects: [projectOne, projectTwo],
  });
  const restored = transition.state;

  assert.equal(restored.activeProjectId, "project-2");
  assert.equal(restored.projectDocuments.projectId, "project-2");
  assert.deepEqual(transition.effects.validWorkspaceProjectIds, [
    "project-1",
    "project-2",
  ]);
});

test("project session normalizes invalid workspace project to a valid project", () => {
  const projectOne = projectFixture("project-1");
  const restored = planProjectTransition(initialProjectSessionState, {
    type: "restore-from-workspace",
    requestedProjectId: "deleted-project",
    projectSourceKey: "api-a",
    projects: [projectOne],
  }).state;

  assert.equal(restored.activeProjectId, "project-1");
  assert.equal(restored.projectDocuments.projectId, "project-1");
});
