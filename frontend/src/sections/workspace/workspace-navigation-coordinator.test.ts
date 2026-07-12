import assert from "node:assert/strict";
import test from "node:test";

import type {
  ProjectScopedRouteState,
  WorkspaceRouteValues,
} from "@/hooks/use-workspace-route-state";
import {
  INITIAL_NAVIGATION_PRESENTATION,
  WorkspaceNavigationCoordinator,
  transitionNavigationPresentation,
  type NavigationCommandOutcome,
  type NavigationPresentation,
  type NavigationPresentationAction,
  type WorkspaceNavigationCoordinatorPorts,
} from "./workspace-navigation-coordinator";
import type {
  RouteCommitOutcome,
  WorkspaceRouteCommitRequest,
} from "./workspace-navigation-route-adapter";

function createDeferred<T>() {
  let reject!: (reason?: unknown) => void;
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    reject = rejectPromise;
    resolve = resolvePromise;
  });
  return { promise, reject, resolve };
}

function applyRouteUpdate(
  route: WorkspaceRouteValues,
  update: ProjectScopedRouteState,
): WorkspaceRouteValues {
  return {
    ...route,
    ...(update.documentIds !== undefined
      ? { documentIds: update.documentIds ?? [] }
      : {}),
    ...(update.projectId !== undefined
      ? { projectId: update.projectId ?? "" }
      : {}),
    ...(update.threadId !== undefined
      ? { threadId: update.threadId ?? null }
      : {}),
  };
}

interface ControlledCommit {
  apply: () => RouteCommitOutcome;
  reject: (error: unknown) => void;
  request: WorkspaceRouteCommitRequest;
  settle: (outcome?: RouteCommitOutcome) => RouteCommitOutcome;
}

function coordinatorHarness({ holdCommits = false } = {}) {
  let route: WorkspaceRouteValues = {
    apiUrl: "http://api.test",
    assistantId: "assistant",
    documentIds: ["doc-1"],
    projectId: "project-1",
    threadId: "thread-1",
  };
  let presentation: NavigationPresentation = INITIAL_NAVIGATION_PRESENTATION;
  let resetCount = 0;
  let resolveThreadProjectId: WorkspaceNavigationCoordinatorPorts["resolveThreadProjectId"] =
    async () => "project-2";
  const activeProjectIds: Array<string | null> = [];
  const commits: ControlledCommit[] = [];
  const effects: string[] = [];
  const failures: string[] = [];
  const presentationStates: NavigationPresentation[] = [];

  const ports: WorkspaceNavigationCoordinatorPorts = {
    commitRoute: async (request) => {
      const deferred = createDeferred<RouteCommitOutcome>();
      let decision: RouteCommitOutcome | null = null;
      const apply = (): RouteCommitOutcome => {
        if (decision) {
          return decision;
        }
        if (!request.isCurrent()) {
          decision = "stale";
          return decision;
        }
        const nextRoute = request.update(route);
        if (nextRoute === null) {
          decision = "rejected";
          return decision;
        }
        route = applyRouteUpdate(route, nextRoute);
        decision = "committed";
        return decision;
      };
      const controlled: ControlledCommit = {
        apply,
        reject: deferred.reject,
        request,
        settle: (outcome = apply()) => {
          deferred.resolve(outcome);
          return outcome;
        },
      };
      commits.push(controlled);
      if (!holdCommits) {
        controlled.settle();
      }
      return deferred.promise;
    },
    logFailure: (message) => {
      failures.push(message);
      effects.push(`failure:${message}`);
    },
    readLatestRoute: () => ({
      apiUrl: route.apiUrl,
      projectId: route.projectId,
      threadId: route.threadId,
    }),
    resetChatSurface: () => {
      resetCount += 1;
      effects.push("reset-chat");
    },
    resolveThreadProjectId: (...args) => resolveThreadProjectId(...args),
    setActiveProjectId: (projectId) => {
      activeProjectIds.push(projectId);
      effects.push(`preference:${projectId ?? "null"}`);
    },
    transitionPresentation: (action) => {
      presentation = transitionNavigationPresentation(presentation, action);
      presentationStates.push(presentation);
      effects.push(`presentation:${action.type}`);
    },
  };
  const coordinator = new WorkspaceNavigationCoordinator(ports);

  return {
    activeProjectIds,
    commits,
    coordinator,
    effects,
    failures,
    presentationStates,
    clearPresentationObservations() {
      presentationStates.length = 0;
    },
    get presentation() {
      return presentation;
    },
    get resetCount() {
      return resetCount;
    },
    get route() {
      return route;
    },
    setRoute(nextRoute: Partial<WorkspaceRouteValues>) {
      route = { ...route, ...nextRoute };
    },
    setThreadResolver(
      resolver: WorkspaceNavigationCoordinatorPorts["resolveThreadProjectId"],
    ) {
      resolveThreadProjectId = resolver;
    },
  };
}

function assertCompletePresentation(state: NavigationPresentation) {
  if (state.view === "projects") {
    assert.deepEqual(Object.keys(state), ["view"]);
    return;
  }
  assert.equal(typeof state.projectId, "string");
  assert.ok(
    state.content === "thread-history" || state.content === "documents",
  );
  assert.ok(
    state.highlightedTab === null ||
      state.highlightedTab === "chats" ||
      state.highlightedTab === "documents",
  );
}

test("route settlement reports current commit and stale superseded commits", async () => {
  const current = coordinatorHarness({ holdCommits: true });
  const currentSelection = current.coordinator.selectProject("project-2");
  assert.equal(current.commits[0]?.settle(), "committed");
  assert.equal(await currentSelection, "committed");
  assert.equal(current.route.projectId, "project-2");
  assert.deepEqual(current.activeProjectIds, ["project-2"]);

  const stale = coordinatorHarness({ holdCommits: true });
  const oldSelection = stale.coordinator.selectProject("project-2");
  const newSelection = stale.coordinator.selectProject("project-3");
  assert.equal(stale.commits[1]?.settle(), "committed");
  assert.equal(await newSelection, "committed");
  assert.equal(stale.commits[0]?.settle(), "stale");
  assert.equal(await oldSelection, "stale");
  assert.deepEqual(stale.activeProjectIds, ["project-3"]);
  assert.equal(stale.route.projectId, "project-3");

  const delayedSettlement = coordinatorHarness({ holdCommits: true });
  const appliedWhileCurrent =
    delayedSettlement.coordinator.selectProject("project-2");
  assert.equal(delayedSettlement.commits[0]?.apply(), "committed");
  const laterIntent = delayedSettlement.coordinator.selectProject("project-3");
  delayedSettlement.commits[1]?.settle();
  assert.equal(await laterIntent, "committed");
  delayedSettlement.commits[0]?.settle();
  assert.equal(await appliedWhileCurrent, "stale");
  assert.equal(delayedSettlement.route.projectId, "project-3");
  assert.deepEqual(delayedSettlement.activeProjectIds, ["project-3"]);
});

test("matching final route values cannot upgrade a stale commit", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const oldSelection = harness.coordinator.selectProject("project-2");
  harness.coordinator.returnToProjectList();
  harness.setRoute({ documentIds: [], projectId: "project-2", threadId: null });

  harness.commits[0]?.settle("stale");

  assert.equal(await oldSelection, "stale");
  assert.equal(harness.route.projectId, "project-2");
  assert.deepEqual(harness.activeProjectIds, []);
});

test("newer intent makes a remote thread lookup stale", async () => {
  const resolvedProject = createDeferred<string | null>();
  const harness = coordinatorHarness();
  harness.setThreadResolver(() => resolvedProject.promise);

  const pendingSelection = harness.coordinator.selectThreadById("thread-2");
  await harness.coordinator.selectProject("project-3");
  resolvedProject.resolve("project-2");

  assert.equal(await pendingSelection, "stale");
  assert.equal(harness.route.projectId, "project-3");
  assert.equal(harness.route.threadId, null);
  assert.deepEqual(harness.presentation, { view: "projects" });
});

test("project-thread selection commits atomically and updates presentation", async () => {
  const harness = coordinatorHarness();

  assert.equal(
    await harness.coordinator.selectProjectThread("project-2", "thread-2"),
    "committed",
  );
  assert.equal(harness.route.projectId, "project-2");
  assert.equal(harness.route.threadId, "thread-2");
  assert.deepEqual(harness.presentation, {
    view: "project",
    projectId: "project-2",
    content: "thread-history",
    highlightedTab: "chats",
  });
  assert.equal(harness.presentationStates.length, 1);
});

test("document ID synchronization distinguishes current, rejected, and stale ownership", async () => {
  const visibleScope = {
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-1",
  };
  const current = coordinatorHarness();
  assert.equal(
    await current.coordinator.syncSelectedDocumentIds({
      documentIds: ["doc-2"],
      visibleScope,
    }),
    "committed",
  );
  assert.deepEqual(current.route.documentIds, ["doc-2"]);

  current.setRoute({ projectId: "project-external" });
  assert.equal(
    await current.coordinator.syncSelectedDocumentIds({
      documentIds: ["doc-rejected"],
      visibleScope,
    }),
    "rejected",
  );

  for (const supersede of [
    (harness: ReturnType<typeof coordinatorHarness>) =>
      harness.coordinator.selectProject("project-2"),
    (harness: ReturnType<typeof coordinatorHarness>) =>
      harness.coordinator.selectProjectThread("project-1", "thread-2"),
    (harness: ReturnType<typeof coordinatorHarness>) => {
      harness.coordinator.openProjectDocuments("project-1");
      return Promise.resolve<NavigationCommandOutcome>("committed");
    },
  ]) {
    const harness = coordinatorHarness({ holdCommits: true });
    const pendingSync = harness.coordinator.syncSelectedDocumentIds({
      documentIds: ["doc-stale"],
      visibleScope,
    });
    const newer = supersede(harness);
    if (harness.commits[1]) {
      harness.commits[1].settle();
    }
    await newer;
    harness.commits[0]?.settle();
    assert.equal(await pendingSync, "stale");
    assert.notDeepEqual(harness.route.documentIds, ["doc-stale"]);
  }
});

test("document ID synchronization rejects a guard-invalidated route", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const pendingSync = harness.coordinator.syncSelectedDocumentIds({
    documentIds: ["doc-2"],
    visibleScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  harness.setRoute({ threadId: "thread-external" });

  assert.equal(harness.commits[0]?.settle(), "rejected");
  assert.equal(await pendingSync, "rejected");
  assert.deepEqual(harness.route.documentIds, ["doc-1"]);
});

for (const selectionKind of [
  "select-created-project",
  "select-ensured-project",
] as const) {
  test(`${selectionKind} capture commits only in its current API and project scope`, async () => {
    const current = coordinatorHarness();
    const capture = current.coordinator.captureProjectSelection({
      kind: selectionKind,
      requestApiUrl: "http://api.test",
    });
    assert.equal(
      await current.coordinator.completeProjectSelection(
        { id: "project-result", name: "Result" },
        capture,
      ),
      "committed",
    );
    assert.equal(current.route.projectId, "project-result");
    assert.deepEqual(current.activeProjectIds, ["project-result"]);

    const replacedApi = coordinatorHarness();
    const apiCapture = replacedApi.coordinator.captureProjectSelection({
      kind: selectionKind,
      requestApiUrl: "http://api.test",
    });
    replacedApi.setRoute({ apiUrl: "http://replacement.test" });
    assert.equal(
      await replacedApi.coordinator.completeProjectSelection(
        { id: "project-result", name: "Result" },
        apiCapture,
      ),
      "stale",
    );
    assert.deepEqual(replacedApi.activeProjectIds, []);

    for (const navigate of [
      (harness: ReturnType<typeof coordinatorHarness>) =>
        harness.coordinator.selectProject("project-newer"),
      (harness: ReturnType<typeof coordinatorHarness>) =>
        harness.coordinator.selectProjectThread("project-1", "thread-newer"),
    ]) {
      const superseded = coordinatorHarness();
      const staleCapture = superseded.coordinator.captureProjectSelection({
        kind: selectionKind,
        requestApiUrl: "http://api.test",
      });
      await navigate(superseded);
      const routeAfterNavigation = superseded.route;
      assert.equal(
        await superseded.coordinator.completeProjectSelection(
          { id: "project-result", name: "Result" },
          staleCapture,
        ),
        "stale",
      );
      assert.deepEqual(superseded.route, routeAfterNavigation);
      assert.deepEqual(superseded.activeProjectIds, [
        routeAfterNavigation.projectId,
      ]);
    }
  });
}

test("project selection capture rejects an initially different request API", async () => {
  const harness = coordinatorHarness();
  const capture = harness.coordinator.captureProjectSelection({
    kind: "select-created-project",
    requestApiUrl: "http://other-api.test",
  });
  assert.equal(
    await harness.coordinator.completeProjectSelection(
      { id: "project-created", name: "Created" },
      capture,
    ),
    "rejected",
  );
});

test("delete fallback commits once only while the deleted project owns the view", async () => {
  const fallback = coordinatorHarness();
  const fallbackCapture =
    fallback.coordinator.captureProjectDelete("project-1");
  assert.equal(
    await fallback.coordinator.completeProjectDelete(
      fallbackCapture,
      "project-2",
    ),
    "committed",
  );
  assert.equal(fallback.route.projectId, "project-2");
  assert.equal(fallback.route.threadId, null);
  assert.deepEqual(fallback.route.documentIds, []);
  assert.deepEqual(fallback.activeProjectIds, ["project-2"]);

  const empty = coordinatorHarness();
  const emptyCapture = empty.coordinator.captureProjectDelete("project-1");
  assert.equal(
    await empty.coordinator.completeProjectDelete(emptyCapture, null),
    "committed",
  );
  assert.equal(empty.route.projectId, "");
  assert.equal(empty.route.threadId, null);
  assert.deepEqual(empty.activeProjectIds, [null]);

  const unrelated = coordinatorHarness();
  const unrelatedCapture = unrelated.coordinator.captureProjectDelete("other");
  assert.equal(
    await unrelated.coordinator.completeProjectDelete(
      unrelatedCapture,
      "project-2",
    ),
    "rejected",
  );
  assert.deepEqual(unrelated.activeProjectIds, []);
});

test("delete completion is stale after project or thread navigation and rejected after external scope change", async () => {
  for (const navigate of [
    (harness: ReturnType<typeof coordinatorHarness>) =>
      harness.coordinator.selectProject("project-2"),
    (harness: ReturnType<typeof coordinatorHarness>) =>
      harness.coordinator.selectProjectThread("project-1", "thread-2"),
  ]) {
    const harness = coordinatorHarness();
    const capture = harness.coordinator.captureProjectDelete("project-1");
    await navigate(harness);
    const routeAfterNavigation = harness.route;
    assert.equal(
      await harness.coordinator.completeProjectDelete(capture, "fallback"),
      "stale",
    );
    assert.deepEqual(harness.route, routeAfterNavigation);
    assert.deepEqual(harness.activeProjectIds, [
      routeAfterNavigation.projectId,
    ]);
  }

  const external = coordinatorHarness();
  const capture = external.coordinator.captureProjectDelete("project-1");
  external.setRoute({ projectId: "project-external" });
  assert.equal(
    await external.coordinator.completeProjectDelete(capture, "fallback"),
    "rejected",
  );
  assert.deepEqual(external.activeProjectIds, []);
});

test("passive preference convergence cannot overwrite an unresolved navigation intent", async () => {
  const winning = coordinatorHarness({ holdCommits: true });
  const toProjectB = winning.coordinator.selectProject("project-b");
  winning.coordinator.convergeActiveProjectPreference("project-a");
  assert.deepEqual(winning.activeProjectIds, []);
  winning.commits[0]?.settle();
  assert.equal(await toProjectB, "committed");
  winning.coordinator.convergeActiveProjectPreference("project-b");
  assert.deepEqual(winning.activeProjectIds, ["project-b"]);

  const superseded = coordinatorHarness({ holdCommits: true });
  const toProjectBStale = superseded.coordinator.selectProject("project-b");
  superseded.coordinator.convergeActiveProjectPreference("project-a");
  const toProjectC = superseded.coordinator.selectProject("project-c");
  superseded.coordinator.convergeActiveProjectPreference("project-a");
  superseded.commits[0]?.settle();
  assert.equal(await toProjectBStale, "stale");
  superseded.commits[1]?.settle();
  assert.equal(await toProjectC, "committed");
  superseded.coordinator.convergeActiveProjectPreference("project-c");
  assert.deepEqual(superseded.activeProjectIds, ["project-c"]);
});

test("commands without preference ownership do not suppress passive convergence", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const pendingSync = harness.coordinator.syncSelectedDocumentIds({
    documentIds: ["doc-2"],
    visibleScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });

  harness.coordinator.convergeActiveProjectPreference("project-1");
  assert.deepEqual(harness.activeProjectIds, ["project-1"]);

  harness.commits[0]?.settle();
  assert.equal(await pendingSync, "committed");
  assert.deepEqual(harness.activeProjectIds, ["project-1"]);
});

test("rejected preference owner releases the latest buffered convergence", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const normalization = harness.coordinator.normalizeActiveProjectRoute({
    activeProjectId: "project-2",
    requestedProjectId: "project-1",
  });
  harness.coordinator.convergeActiveProjectPreference("project-old");
  harness.coordinator.convergeActiveProjectPreference("project-current");
  assert.deepEqual(harness.activeProjectIds, []);

  harness.setRoute({ projectId: "project-current" });
  assert.equal(harness.commits[0]?.settle(), "rejected");
  assert.equal(await normalization, "rejected");
  assert.deepEqual(harness.activeProjectIds, ["project-current"]);
});

test("stale owner settling before a rejected current owner preserves buffered convergence", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const staleSelection = harness.coordinator.selectProject("project-a");
  harness.coordinator.convergeActiveProjectPreference("project-passive");
  const rejectedNormalization = harness.coordinator.normalizeActiveProjectRoute(
    {
      activeProjectId: "project-b",
      requestedProjectId: "project-1",
    },
  );

  assert.equal(harness.commits[0]?.settle(), "stale");
  assert.equal(await staleSelection, "stale");
  assert.deepEqual(harness.activeProjectIds, []);

  harness.setRoute({ projectId: "project-external" });
  assert.equal(harness.commits[1]?.settle(), "rejected");
  assert.equal(await rejectedNormalization, "rejected");
  assert.deepEqual(harness.activeProjectIds, ["project-passive"]);
});

test("failed current owner settling before a stale owner releases buffered convergence once", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const staleSelection = harness.coordinator.selectProject("project-a");
  harness.coordinator.convergeActiveProjectPreference("project-passive");
  const failedSelection = harness.coordinator.selectProject("project-b");

  harness.commits[1]?.reject(new Error("route failed"));
  assert.equal(await failedSelection, "failed");
  assert.deepEqual(harness.activeProjectIds, ["project-passive"]);

  assert.equal(harness.commits[0]?.settle(), "stale");
  assert.equal(await staleSelection, "stale");
  assert.deepEqual(harness.activeProjectIds, ["project-passive"]);
});

test("same-route New Chat still resets the chat surface", async () => {
  const harness = coordinatorHarness();
  harness.setRoute({ threadId: null });

  assert.equal(
    await harness.coordinator.startNewChat("project-1"),
    "committed",
  );
  assert.equal(harness.resetCount, 1);
  assert.equal(harness.route.threadId, null);
});

test("project-free New Chat clears the thread without project presentation or preference", async () => {
  const harness = coordinatorHarness();

  assert.equal(await harness.coordinator.startNewChat(""), "committed");
  assert.equal(harness.route.projectId, "project-1");
  assert.equal(harness.route.threadId, null);
  assert.equal(harness.resetCount, 1);
  assert.deepEqual(harness.activeProjectIds, []);
  assert.deepEqual(harness.presentationStates, []);
});

test("thread lookup rejection and failure have no navigation presentation effects", async () => {
  const missing = coordinatorHarness();
  missing.setThreadResolver(async () => null);
  assert.equal(
    await missing.coordinator.selectThreadById("missing-thread"),
    "rejected",
  );
  assert.deepEqual(missing.presentationStates, []);
  assert.equal(missing.resetCount, 0);
  assert.deepEqual(missing.activeProjectIds, []);
  assert.deepEqual(missing.failures, []);
  assert.equal(missing.route.threadId, "thread-1");

  const failed = coordinatorHarness();
  failed.setThreadResolver(async () => {
    throw new Error("lookup failed");
  });
  assert.equal(
    await failed.coordinator.selectThreadById("broken-thread"),
    "failed",
  );
  assert.deepEqual(failed.presentationStates, []);
  assert.equal(failed.resetCount, 0);
  assert.deepEqual(failed.activeProjectIds, []);
  assert.deepEqual(failed.failures, ["Failed to select thread"]);
  assert.equal(failed.route.threadId, "thread-1");
});

test("project New Thread applies effects only for its current outcome", async () => {
  const current = coordinatorHarness();
  assert.equal(
    await current.coordinator.startNewThreadInProject("project-2"),
    "committed",
  );
  assert.equal(current.route.projectId, "project-2");
  assert.equal(current.route.threadId, null);
  assert.equal(current.resetCount, 1);
  assert.deepEqual(current.activeProjectIds, ["project-2"]);
  assert.deepEqual(current.presentationStates, [
    {
      view: "project",
      projectId: "project-2",
      content: "thread-history",
      highlightedTab: null,
    },
  ]);

  const stale = coordinatorHarness({ holdCommits: true });
  const staleNewThread = stale.coordinator.startNewThreadInProject("project-2");
  stale.coordinator.returnToProjectList();
  stale.clearPresentationObservations();
  stale.commits[0]?.settle();
  assert.equal(await staleNewThread, "stale");
  assert.deepEqual(stale.presentationStates, []);
  assert.equal(stale.resetCount, 0);
  assert.deepEqual(stale.activeProjectIds, []);

  const failed = coordinatorHarness({ holdCommits: true });
  const failedNewThread =
    failed.coordinator.startNewThreadInProject("project-2");
  failed.coordinator.convergeActiveProjectPreference("project-1");
  assert.deepEqual(failed.activeProjectIds, []);
  failed.commits[0]?.reject(new Error("route failed"));
  assert.equal(await failedNewThread, "failed");
  assert.deepEqual(failed.presentationStates, []);
  assert.equal(failed.resetCount, 0);
  assert.deepEqual(failed.activeProjectIds, ["project-1"]);
  assert.deepEqual(failed.failures, ["Failed to start project thread"]);
});

test("authoritative repair and missing-thread cleanup use coordinator commits", async () => {
  const harness = coordinatorHarness();

  assert.equal(
    await harness.coordinator.repairSelectedThreadProject({
      projectId: "project-2",
      threadId: "thread-1",
    }),
    "committed",
  );
  assert.equal(harness.route.projectId, "project-2");
  assert.equal(
    await harness.coordinator.clearThreadForCurrentProject(),
    "committed",
  );
  assert.equal(harness.route.threadId, null);
});

test("presentation-producing public commands each emit one complete state", async () => {
  const commands: Array<
    (harness: ReturnType<typeof coordinatorHarness>) => Promise<unknown> | void
  > = [
    (harness) =>
      harness.coordinator.selectProjectThread("project-2", "thread-2"),
    (harness) => harness.coordinator.startNewThreadInProject("project-2"),
    async (harness) => {
      harness.coordinator.showProjectThreadHistory("project-1");
      harness.clearPresentationObservations();
      await harness.coordinator.startNewChat("project-1");
    },
    (harness) => harness.coordinator.selectThreadById("thread-2"),
    (harness) =>
      harness.coordinator.repairSelectedThreadProject({
        projectId: "project-2",
        threadId: "thread-1",
      }),
    (harness) => harness.coordinator.showProjectThreadHistory("project-1"),
    (harness) => harness.coordinator.openProjectDocuments("project-1"),
    (harness) => harness.coordinator.returnToProjectList(),
  ];

  for (const run of commands) {
    const harness = coordinatorHarness();
    await run(harness);
    assert.equal(harness.presentationStates.length, 1);
    assertCompletePresentation(harness.presentationStates[0]!);
  }
});

test("public commands without presentation actions leave presentation unchanged", async () => {
  const commands: Array<
    (harness: ReturnType<typeof coordinatorHarness>) => Promise<unknown> | void
  > = [
    (harness) => harness.coordinator.selectProject("project-2"),
    (harness) => harness.coordinator.clearThreadForCurrentProject(),
    (harness) =>
      harness.coordinator.clearThreadForDeletedThread({
        projectId: "project-1",
        threadId: "thread-1",
      }),
    (harness) =>
      harness.coordinator.normalizeActiveProjectRoute({
        activeProjectId: "project-2",
        requestedProjectId: "project-1",
      }),
    (harness) =>
      harness.coordinator.syncSelectedDocumentIds({
        documentIds: ["doc-2"],
        visibleScope: {
          apiUrl: "http://api.test",
          projectId: "project-1",
          threadId: "thread-1",
        },
      }),
    async (harness) => {
      const capture = harness.coordinator.captureProjectSelection({
        kind: "select-created-project",
        requestApiUrl: "http://api.test",
      });
      await harness.coordinator.completeProjectSelection(
        { id: "project-2", name: "Project 2" },
        capture,
      );
    },
    async (harness) => {
      const capture = harness.coordinator.captureProjectDelete("project-1");
      await harness.coordinator.completeProjectDelete(capture, "project-2");
    },
    (harness) =>
      harness.coordinator.convergeActiveProjectPreference("project-1"),
  ];

  for (const run of commands) {
    const harness = coordinatorHarness();
    await run(harness);
    assert.deepEqual(harness.presentation, INITIAL_NAVIGATION_PRESENTATION);
    assert.deepEqual(harness.presentationStates, []);
  }
});

test("rejected, stale, and failed outcomes do not transition presentation", async () => {
  const rejected = coordinatorHarness();
  assert.equal(
    await rejected.coordinator.clearThreadForDeletedThread({
      projectId: "other",
      threadId: "thread-1",
    }),
    "rejected",
  );
  assert.deepEqual(rejected.presentationStates, []);

  const stale = coordinatorHarness({ holdCommits: true });
  const old = stale.coordinator.selectProjectThread("project-2", "thread-2");
  stale.coordinator.returnToProjectList();
  stale.clearPresentationObservations();
  stale.commits[0]?.settle();
  assert.equal(await old, "stale");
  assert.deepEqual(stale.presentationStates, []);

  const failed = coordinatorHarness({ holdCommits: true });
  const failure = failed.coordinator.selectProjectThread(
    "project-2",
    "thread-2",
  );
  failed.commits[0]?.reject(new Error("route failed"));
  assert.equal(await failure, "failed");
  assert.deepEqual(failed.failures, ["Failed to select project thread"]);
  assert.deepEqual(failed.presentationStates, []);

  const staleFailure = coordinatorHarness({ holdCommits: true });
  const staleRequest = staleFailure.coordinator.selectProject("project-2");
  staleFailure.coordinator.returnToProjectList();
  staleFailure.commits[0]?.reject(new Error("late failure"));
  assert.equal(await staleRequest, "stale");
  assert.deepEqual(staleFailure.failures, []);
});

test("presentation transitions always produce one complete state", () => {
  const actions: NavigationPresentationAction[] = [
    { projectId: "project-1", type: "show-project-threads" },
    { projectId: "project-1", type: "show-project-documents" },
    { projectId: "project-1", type: "show-project-new-thread" },
    { projectId: "project-1", type: "show-header-new-chat" },
    { type: "return-to-projects" },
  ];
  let presentation = INITIAL_NAVIGATION_PRESENTATION;

  for (const action of actions) {
    presentation = transitionNavigationPresentation(presentation, action);
    assertCompletePresentation(presentation);
  }
});
