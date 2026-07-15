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
  type ProjectDeleteCapture,
  type ProjectSelectionCapture,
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
  const commits: ControlledCommit[] = [];
  const failures: string[] = [];
  const presentationStates: NavigationPresentation[] = [];

  const ports: WorkspaceNavigationCoordinatorPorts = {
    commitRoute: async (request: WorkspaceRouteCommitRequest) => {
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
    logFailure: (message) => failures.push(message),
    readLatestRoute: () => ({
      apiUrl: route.apiUrl,
      projectId: route.projectId,
      threadId: route.threadId,
    }),
    resetChatSurface: () => {
      resetCount += 1;
    },
    resolveThreadProjectId: (...args) => resolveThreadProjectId(...args),
    transitionPresentation: (action) => {
      presentation = transitionNavigationPresentation(presentation, action);
      presentationStates.push(presentation);
    },
  };
  const coordinator = new WorkspaceNavigationCoordinator(ports);

  return {
    commits,
    coordinator,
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

type Harness = ReturnType<typeof coordinatorHarness>;

const PROJECT_THREADS_PRESENTATION: NavigationPresentation = {
  view: "project",
  content: "thread-history",
  highlightedTab: "chats",
};

const PROJECT_NEW_THREAD_PRESENTATION: NavigationPresentation = {
  view: "project",
  content: "thread-history",
  highlightedTab: null,
};

interface AsyncCommandCase {
  expectedPresentation?: NavigationPresentation;
  expectedResetCount?: number;
  expectedRoute: Partial<WorkspaceRouteValues>;
  name: string;
  start: (harness: Harness) => Promise<NavigationCommandOutcome>;
}

const visibleScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

const asyncCommandCases: AsyncCommandCase[] = [
  {
    name: "selectProject",
    start: (harness) => harness.coordinator.selectProject("project-2"),
    expectedRoute: {
      documentIds: [],
      projectId: "project-2",
      threadId: null,
    },
  },
  {
    name: "selectProjectThread",
    start: (harness) =>
      harness.coordinator.selectProjectThread("project-2", "thread-2"),
    expectedRoute: { projectId: "project-2", threadId: "thread-2" },
    expectedPresentation: PROJECT_THREADS_PRESENTATION,
  },
  {
    name: "startNewThreadInProject",
    start: (harness) =>
      harness.coordinator.startNewThreadInProject("project-2"),
    expectedRoute: {
      documentIds: [],
      projectId: "project-2",
      threadId: null,
    },
    expectedPresentation: PROJECT_NEW_THREAD_PRESENTATION,
    expectedResetCount: 1,
  },
  {
    name: "startNewChat",
    start: (harness) => harness.coordinator.startNewChat("project-1"),
    expectedRoute: { projectId: "project-1", threadId: null },
    expectedPresentation: INITIAL_NAVIGATION_PRESENTATION,
    expectedResetCount: 1,
  },
  {
    name: "selectThreadById",
    start: (harness) => harness.coordinator.selectThreadById("thread-2"),
    expectedRoute: { projectId: "project-2", threadId: "thread-2" },
    expectedPresentation: PROJECT_THREADS_PRESENTATION,
  },
  {
    name: "clearThreadForCurrentProject",
    start: (harness) => harness.coordinator.clearThreadForCurrentProject(),
    expectedRoute: { projectId: "project-1", threadId: null },
  },
  {
    name: "clearThreadForDeletedThread",
    start: (harness) =>
      harness.coordinator.clearThreadForDeletedThread({
        projectId: "project-1",
        threadId: "thread-1",
      }),
    expectedRoute: { projectId: "project-1", threadId: null },
  },
  {
    name: "normalizeActiveProjectRoute",
    start: (harness) =>
      harness.coordinator.normalizeActiveProjectRoute({
        activeProjectId: "project-2",
        requestedProjectId: "project-1",
      }),
    expectedRoute: {
      documentIds: [],
      projectId: "project-2",
      threadId: null,
    },
  },
  {
    name: "repairSelectedThreadProject",
    start: (harness) =>
      harness.coordinator.repairSelectedThreadProject({
        projectId: "project-2",
        threadId: "thread-1",
      }),
    expectedRoute: {
      documentIds: [],
      projectId: "project-2",
      threadId: "thread-1",
    },
    expectedPresentation: PROJECT_THREADS_PRESENTATION,
  },
  {
    name: "syncSelectedDocumentIds",
    start: (harness) =>
      harness.coordinator.syncSelectedDocumentIds({
        documentIds: ["doc-2"],
        visibleScope,
      }),
    expectedRoute: { documentIds: ["doc-2"] },
  },
  {
    name: "created project selection completion",
    start: (harness) => {
      const capture = harness.coordinator.captureProjectSelection({
        kind: "select-created-project",
        requestApiUrl: "http://api.test",
      });
      return harness.coordinator.completeProjectSelection(
        { id: "project-result", name: "Result" },
        capture,
      );
    },
    expectedRoute: {
      documentIds: [],
      projectId: "project-result",
      threadId: null,
    },
  },
  {
    name: "ensured project selection completion",
    start: (harness) => {
      const capture = harness.coordinator.captureProjectSelection({
        kind: "select-ensured-project",
        requestApiUrl: "http://api.test",
      });
      return harness.coordinator.completeProjectSelection(
        { id: "project-result", name: "Result" },
        capture,
      );
    },
    expectedRoute: {
      documentIds: [],
      projectId: "project-result",
      threadId: null,
    },
  },
  {
    name: "project delete completion",
    start: (harness) => {
      const capture = harness.coordinator.captureProjectDelete("project-1");
      return harness.coordinator.completeProjectDelete(capture, "project-2");
    },
    expectedRoute: {
      documentIds: [],
      projectId: "project-2",
      threadId: null,
    },
  },
];

async function waitForCommit(harness: Harness) {
  for (let index = 0; index < 10 && harness.commits.length === 0; index += 1) {
    await Promise.resolve();
  }
  assert.equal(harness.commits.length, 1);
}

for (const commandCase of asyncCommandCases) {
  test(`${commandCase.name} applies a delayed current settlement`, async () => {
    const harness = coordinatorHarness({ holdCommits: true });
    const pending = commandCase.start(harness);
    await waitForCommit(harness);

    assert.equal(harness.commits[0]?.settle(), "committed");
    assert.equal(await pending, "committed");
    assert.deepEqual(harness.route, {
      apiUrl: "http://api.test",
      assistantId: "assistant",
      documentIds: ["doc-1"],
      projectId: "project-1",
      threadId: "thread-1",
      ...commandCase.expectedRoute,
    });
    assert.equal(harness.resetCount, commandCase.expectedResetCount ?? 0);
    assert.deepEqual(
      harness.presentation,
      commandCase.expectedPresentation ?? INITIAL_NAVIGATION_PRESENTATION,
    );
  });

  test(`${commandCase.name} suppresses a delayed stale settlement`, async () => {
    const harness = coordinatorHarness({ holdCommits: true });
    const routeBefore = harness.route;
    const pending = commandCase.start(harness);
    await waitForCommit(harness);

    harness.coordinator.returnToProjectList();
    harness.clearPresentationObservations();
    assert.equal(harness.commits[0]?.settle(), "stale");

    assert.equal(await pending, "stale");
    assert.deepEqual(harness.route, routeBefore);
    assert.equal(harness.resetCount, 0);
    assert.deepEqual(harness.presentation, INITIAL_NAVIGATION_PRESENTATION);
    assert.deepEqual(harness.presentationStates, []);
  });
}

test("a commit applied while current runs no continuation after later supersession", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const pending = harness.coordinator.startNewThreadInProject("project-2");

  assert.equal(harness.commits[0]?.apply(), "committed");
  harness.coordinator.returnToProjectList();
  harness.clearPresentationObservations();
  harness.commits[0]?.settle();

  assert.equal(await pending, "stale");
  assert.equal(harness.route.projectId, "project-2");
  assert.equal(harness.route.threadId, null);
  assert.equal(harness.resetCount, 0);
  assert.deepEqual(harness.presentationStates, []);
});

test("matching final route values cannot upgrade a stale commit", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const oldSelection = harness.coordinator.selectProject("project-2");
  harness.coordinator.returnToProjectList();
  harness.setRoute({ documentIds: [], projectId: "project-2", threadId: null });

  harness.commits[0]?.settle("stale");

  assert.equal(await oldSelection, "stale");
  assert.equal(harness.route.projectId, "project-2");
});

test("same-route New Chat resets and updates presentation synchronously", async () => {
  const harness = coordinatorHarness();
  harness.setRoute({ threadId: null });
  harness.coordinator.showProjectThreadHistory();
  harness.clearPresentationObservations();
  const routeBefore = harness.route;

  const result = harness.coordinator.startNewChat("project-1");

  assert.equal(harness.resetCount, 1);
  assert.deepEqual(harness.presentationStates, [
    PROJECT_NEW_THREAD_PRESENTATION,
  ]);
  assert.deepEqual(harness.presentation, PROJECT_NEW_THREAD_PRESENTATION);
  assert.equal(harness.commits.length, 0);
  assert.deepEqual(harness.route, routeBefore);
  assert.equal(await result, "committed");
});

test("project-free same-route New Chat resets synchronously without navigation", async () => {
  const harness = coordinatorHarness();
  harness.setRoute({ threadId: null });
  const routeBefore = harness.route;

  const result = harness.coordinator.startNewChat("");

  assert.equal(harness.resetCount, 1);
  assert.deepEqual(harness.presentationStates, []);
  assert.equal(harness.commits.length, 0);
  assert.deepEqual(harness.route, routeBefore);
  assert.equal(await result, "committed");
});

test("same-route New Chat retires an older route-changing New Chat", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  harness.setRoute({ threadId: null });
  const oldResult = harness.coordinator.startNewChat("project-2");

  const currentResult = harness.coordinator.startNewChat("project-1");

  assert.equal(harness.resetCount, 1);
  assert.equal(harness.commits.length, 1);
  assert.equal(await currentResult, "committed");
  assert.equal(harness.commits[0]?.settle(), "stale");
  assert.equal(await oldResult, "stale");
  assert.equal(harness.route.projectId, "project-1");
  assert.equal(harness.route.threadId, null);
  assert.deepEqual(harness.route.documentIds, ["doc-1"]);
});

test("route-changing New Chat waits for the route commit before resetting", async () => {
  const harness = coordinatorHarness({ holdCommits: true });
  const result = harness.coordinator.startNewChat("project-2");

  assert.equal(harness.commits.length, 1);
  assert.equal(harness.resetCount, 0);
  assert.deepEqual(harness.presentationStates, []);
  assert.equal(harness.route.projectId, "project-1");
  assert.equal(harness.route.threadId, "thread-1");

  assert.equal(harness.commits[0]?.settle(), "committed");
  assert.equal(await result, "committed");
  assert.equal(harness.resetCount, 1);
  assert.equal(harness.route.projectId, "project-2");
  assert.equal(harness.route.threadId, null);
  assert.deepEqual(harness.route.documentIds, ["doc-1"]);
});

test("rejected and failed route-changing New Chat commands do not reset", async () => {
  const rejected = coordinatorHarness({ holdCommits: true });
  const rejectedResult = rejected.coordinator.startNewChat("project-2");
  rejected.commits[0]?.settle("rejected");

  assert.equal(await rejectedResult, "rejected");
  assert.equal(rejected.resetCount, 0);
  assert.deepEqual(rejected.presentationStates, []);

  const failed = coordinatorHarness({ holdCommits: true });
  const failedResult = failed.coordinator.startNewChat("project-2");
  failed.commits[0]?.reject(new Error("route failed"));

  assert.equal(await failedResult, "failed");
  assert.deepEqual(failed.failures, ["Failed to start new chat"]);
  assert.equal(failed.resetCount, 0);
  assert.deepEqual(failed.presentationStates, []);
});

test("project-free New Chat clears only the thread and resets chat", async () => {
  const harness = coordinatorHarness();

  assert.equal(await harness.coordinator.startNewChat(""), "committed");
  assert.equal(harness.route.projectId, "project-1");
  assert.equal(harness.route.threadId, null);
  assert.deepEqual(harness.route.documentIds, ["doc-1"]);
  assert.equal(harness.resetCount, 1);
  assert.deepEqual(harness.presentationStates, []);
});

test("thread lookup rejection and failure have no route or UI effects", async () => {
  const missing = coordinatorHarness();
  missing.setThreadResolver(async () => null);
  assert.equal(
    await missing.coordinator.selectThreadById("missing-thread"),
    "rejected",
  );
  assert.equal(missing.route.threadId, "thread-1");
  assert.equal(missing.resetCount, 0);
  assert.deepEqual(missing.presentationStates, []);
  assert.deepEqual(missing.failures, []);

  const failed = coordinatorHarness();
  failed.setThreadResolver(async () => {
    throw new Error("lookup failed");
  });
  assert.equal(
    await failed.coordinator.selectThreadById("broken-thread"),
    "failed",
  );
  assert.equal(failed.route.threadId, "thread-1");
  assert.equal(failed.resetCount, 0);
  assert.deepEqual(failed.presentationStates, []);
  assert.deepEqual(failed.failures, ["Failed to select thread"]);
});

test("a superseded remote thread lookup never reaches the route adapter", async () => {
  const resolvedProject = createDeferred<string | null>();
  const harness = coordinatorHarness();
  harness.setThreadResolver(() => resolvedProject.promise);

  const pendingSelection = harness.coordinator.selectThreadById("thread-2");
  await harness.coordinator.selectProject("project-3");
  resolvedProject.resolve("project-2");

  assert.equal(await pendingSelection, "stale");
  assert.equal(harness.route.projectId, "project-3");
  assert.equal(harness.route.threadId, null);
});

test("scope-bound commands reject external route changes", async () => {
  const syncHarness = coordinatorHarness({ holdCommits: true });
  const pendingSync = syncHarness.coordinator.syncSelectedDocumentIds({
    documentIds: ["doc-2"],
    visibleScope,
  });
  syncHarness.setRoute({ threadId: "thread-external" });
  assert.equal(syncHarness.commits[0]?.settle(), "rejected");
  assert.equal(await pendingSync, "rejected");
  assert.deepEqual(syncHarness.route.documentIds, ["doc-1"]);

  const clearHarness = coordinatorHarness();
  assert.equal(
    await clearHarness.coordinator.clearThreadForDeletedThread({
      projectId: "other-project",
      threadId: "thread-1",
    }),
    "rejected",
  );
});

for (const kind of [
  "select-created-project",
  "select-ensured-project",
] as const) {
  test(`${kind} capture enforces request API and full visible scope`, async () => {
    const wrongRequestApi = coordinatorHarness();
    const wrongApiCapture = wrongRequestApi.coordinator.captureProjectSelection(
      {
        kind,
        requestApiUrl: "http://other-api.test",
      },
    );
    assert.equal(
      await wrongRequestApi.coordinator.completeProjectSelection(
        { id: "project-result", name: "Result" },
        wrongApiCapture,
      ),
      "rejected",
    );

    const replacedApi = coordinatorHarness();
    const apiCapture = replacedApi.coordinator.captureProjectSelection({
      kind,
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

    const changedThread = coordinatorHarness();
    const threadCapture = changedThread.coordinator.captureProjectSelection({
      kind,
      requestApiUrl: "http://api.test",
    });
    changedThread.setRoute({ threadId: "thread-external" });
    assert.equal(
      await changedThread.coordinator.completeProjectSelection(
        { id: "project-result", name: "Result" },
        threadCapture,
      ),
      "rejected",
    );
  });
}

test("delete completion applies fallback only for its captured visible scope", async () => {
  const empty = coordinatorHarness();
  const emptyCapture = empty.coordinator.captureProjectDelete("project-1");
  assert.equal(
    await empty.coordinator.completeProjectDelete(emptyCapture, null),
    "committed",
  );
  assert.equal(empty.route.projectId, "");
  assert.equal(empty.route.threadId, null);
  assert.deepEqual(empty.route.documentIds, []);

  const unrelated = coordinatorHarness();
  const unrelatedCapture = unrelated.coordinator.captureProjectDelete("other");
  assert.equal(
    await unrelated.coordinator.completeProjectDelete(
      unrelatedCapture,
      "project-2",
    ),
    "rejected",
  );

  const changedThread = coordinatorHarness();
  const changedCapture =
    changedThread.coordinator.captureProjectDelete("project-1");
  changedThread.setRoute({ threadId: "thread-external" });
  assert.equal(
    await changedThread.coordinator.completeProjectDelete(
      changedCapture,
      "project-2",
    ),
    "rejected",
  );
});

interface MutationCompletionCase {
  capture: (harness: Harness) => ProjectDeleteCapture | ProjectSelectionCapture;
  complete: (
    harness: Harness,
    capture: ProjectDeleteCapture | ProjectSelectionCapture,
  ) => Promise<NavigationCommandOutcome>;
  name: string;
}

const mutationCompletionCases: MutationCompletionCase[] = [
  ...(["select-created-project", "select-ensured-project"] as const).map(
    (kind): MutationCompletionCase => ({
      name: kind,
      capture: (harness) =>
        harness.coordinator.captureProjectSelection({
          kind,
          requestApiUrl: "http://api.test",
        }),
      complete: (harness, capture) =>
        harness.coordinator.completeProjectSelection(
          { id: "project-result", name: "Result" },
          capture as ProjectSelectionCapture,
        ),
    }),
  ),
  {
    name: "delete-project",
    capture: (harness) => harness.coordinator.captureProjectDelete("project-1"),
    complete: (harness, capture) =>
      harness.coordinator.completeProjectDelete(
        capture as ProjectDeleteCapture,
        "project-result",
      ),
  },
];

for (const mutationCase of mutationCompletionCases) {
  for (const supersedingIntent of ["navigation", "presentation"] as const) {
    test(`${mutationCase.name} completion is stale after newer ${supersedingIntent} intent`, async () => {
      const harness = coordinatorHarness();
      const capture = mutationCase.capture(harness);

      if (supersedingIntent === "navigation") {
        assert.equal(
          await harness.coordinator.selectProject("project-newer"),
          "committed",
        );
      } else {
        harness.coordinator.openProjectDocuments();
      }

      const routeAfterNewerIntent = harness.route;
      const presentationAfterNewerIntent = harness.presentation;
      const commitCountBeforeCompletion = harness.commits.length;
      const resetCountBeforeCompletion = harness.resetCount;

      assert.equal(await mutationCase.complete(harness, capture), "stale");
      assert.equal(harness.commits.length, commitCountBeforeCompletion);
      assert.deepEqual(harness.route, routeAfterNewerIntent);
      assert.equal(harness.resetCount, resetCountBeforeCompletion);
      assert.deepEqual(harness.presentation, presentationAfterNewerIntent);
    });
  }
}

test("capture completion rejects structurally forged and foreign captures", async () => {
  const harness = coordinatorHarness();
  const foreignHarness = coordinatorHarness();
  const foreignSelection = foreignHarness.coordinator.captureProjectSelection({
    kind: "select-created-project",
    requestApiUrl: "http://api.test",
  });
  const forgedDelete = {
    current: () => true,
    deletedProjectId: "project-1",
    scope: visibleScope,
  } as unknown as ProjectDeleteCapture;

  assert.equal(
    await harness.coordinator.completeProjectSelection(
      { id: "project-result", name: "Result" },
      foreignSelection,
    ),
    "rejected",
  );
  assert.equal(
    await harness.coordinator.completeProjectDelete(
      forgedDelete,
      "project-result",
    ),
    "rejected",
  );
  assert.equal(harness.commits.length, 0);
});

test("failed and stale route errors do not apply UI effects", async () => {
  const failed = coordinatorHarness({ holdCommits: true });
  const failure = failed.coordinator.startNewThreadInProject("project-2");
  failed.commits[0]?.reject(new Error("route failed"));
  assert.equal(await failure, "failed");
  assert.deepEqual(failed.failures, ["Failed to start project thread"]);
  assert.equal(failed.resetCount, 0);
  assert.deepEqual(failed.presentationStates, []);

  const stale = coordinatorHarness({ holdCommits: true });
  const staleFailure = stale.coordinator.startNewThreadInProject("project-2");
  stale.coordinator.returnToProjectList();
  stale.clearPresentationObservations();
  stale.commits[0]?.reject(new Error("late route failure"));
  assert.equal(await staleFailure, "stale");
  assert.deepEqual(stale.failures, []);
  assert.equal(stale.resetCount, 0);
  assert.deepEqual(stale.presentationStates, []);
});

test("presentation stores only UI state, never route identity", () => {
  const actions: NavigationPresentationAction[] = [
    { type: "show-project-threads" },
    { type: "show-project-documents" },
    { type: "show-project-new-thread" },
    { type: "show-header-new-chat" },
    { type: "return-to-projects" },
  ];
  let presentation = INITIAL_NAVIGATION_PRESENTATION;

  for (const action of actions) {
    presentation = transitionNavigationPresentation(presentation, action);
    assert.equal("projectId" in presentation, false);
    assert.equal("threadId" in presentation, false);
  }
});
