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
  type NavigationPresentation,
  type NavigationPresentationAction,
  type WorkspaceNavigationCoordinatorPorts,
} from "./workspace-navigation-coordinator";

function createDeferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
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

function coordinatorHarness(
  overrides: Partial<WorkspaceNavigationCoordinatorPorts> = {},
) {
  let route: WorkspaceRouteValues = {
    apiUrl: "http://api.test",
    assistantId: "assistant",
    documentIds: ["doc-1"],
    projectId: "project-1",
    threadId: "thread-1",
  };
  let presentation: NavigationPresentation = INITIAL_NAVIGATION_PRESENTATION;
  const activeProjectIds: Array<string | null> = [];
  const failures: string[] = [];
  let resetCount = 0;
  const ports: WorkspaceNavigationCoordinatorPorts = {
    commitRoute: async ({ isCurrent, update }) => {
      if (!isCurrent()) {
        return "stale";
      }
      const nextRoute = update(route);
      if (nextRoute === null) {
        return "rejected";
      }
      route = applyRouteUpdate(route, nextRoute);
      return "committed";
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
    resolveThreadProjectId: async () => "project-2",
    setActiveProjectId: (projectId) => activeProjectIds.push(projectId),
    transitionPresentation: (action) => {
      presentation = transitionNavigationPresentation(presentation, action);
    },
    ...overrides,
  };
  const coordinator = new WorkspaceNavigationCoordinator(ports);

  return {
    activeProjectIds,
    coordinator,
    failures,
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
  };
}

test("newer intent makes a remote thread lookup stale", async () => {
  const resolvedProject = createDeferred<string | null>();
  const harness = coordinatorHarness({
    resolveThreadProjectId: () => resolvedProject.promise,
  });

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
});

test("project selection and deletion captures reject changed visible scope", async () => {
  const harness = coordinatorHarness();
  const selectionCapture = harness.coordinator.captureProjectSelection({
    kind: "select-created-project",
    requestApiUrl: "http://api.test",
  });
  harness.setRoute({ projectId: "project-external" });
  assert.equal(
    await harness.coordinator.completeProjectSelection(
      { id: "project-created", name: "Created" },
      selectionCapture,
    ),
    "rejected",
  );

  harness.setRoute({ projectId: "project-1" });
  const deleteCapture = harness.coordinator.captureProjectDelete("project-1");
  harness.setRoute({ projectId: "project-external" });
  assert.equal(
    await harness.coordinator.completeProjectDelete(deleteCapture, "project-2"),
    "rejected",
  );
  assert.equal(harness.route.projectId, "project-external");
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
    if (presentation.view === "projects") {
      assert.deepEqual(Object.keys(presentation), ["view"]);
    } else {
      assert.equal(typeof presentation.projectId, "string");
      assert.ok(
        presentation.content === "thread-history" ||
          presentation.content === "documents",
      );
    }
  }
});
