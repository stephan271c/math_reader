import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import { act, render, waitFor } from "@testing-library/react";

import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  useProjectRouteActions,
  type ProjectRouteActions,
} from "./use-project-route-actions";
import type { ProjectScopedRouteState } from "./use-workspace-route-state";

function ProjectRouteActionsProbe({
  apiUrl,
  onControls,
  onRouteUpdate,
  projectId,
}: {
  apiUrl: string;
  onControls: (controls: ProjectRouteActions) => void;
  onRouteUpdate: (routeState: ProjectScopedRouteState) => Promise<void> | void;
  projectId: string;
}) {
  const actions = useProjectRouteActions({
    apiUrl,
    visibleProjectId: projectId,
    setProjectScopedRouteState: async (routeState) => {
      await onRouteUpdate(routeState);
      return new URLSearchParams();
    },
  });

  useEffect(() => {
    onControls(actions);
  }, [actions, onControls]);

  return null;
}

function createDeferred<T>() {
  let resolve: (value: T | PromiseLike<T>) => void = () => undefined;
  let reject: (reason?: unknown) => void = () => undefined;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function renderProjectRouteActionsHarness(
  apiUrl: string,
  projectId = "",
  options: {
    onRouteUpdate?: (
      routeState: ProjectScopedRouteState,
    ) => Promise<void> | void;
  } = {},
) {
  const routeUpdates: ProjectScopedRouteState[] = [];
  let controls: ProjectRouteActions | null = null;

  const renderElement = (nextApiUrl: string, nextProjectId = projectId) =>
    createElement(ProjectRouteActionsProbe, {
      apiUrl: nextApiUrl,
      onControls: (nextControls) => {
        controls = nextControls;
      },
      onRouteUpdate: (routeState) => {
        routeUpdates.push(routeState);
        return options.onRouteUpdate?.(routeState);
      },
      projectId: nextProjectId,
    });

  const view = render(renderElement(apiUrl));

  return {
    routeUpdates,
    get controls() {
      assert.ok(controls);
      return controls;
    },
    rerender: (nextApiUrl: string, nextProjectId = projectId) => {
      view.rerender(renderElement(nextApiUrl, nextProjectId));
    },
    unmount: view.unmount,
  };
}

test("selectProject clears project-scoped route params and writes workspace preference", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const harness = renderProjectRouteActionsHarness("http://api.test");

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.selectProject("project-2");
    });

    assert.deepEqual(harness.routeUpdates, [
      {
        documentIds: null,
        projectId: "project-2",
        threadId: null,
      },
    ]);
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-2",
    );
  } finally {
    harness.unmount();
  }
});

test("selectProjectForNewThread preserves document route params by omission", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const harness = renderProjectRouteActionsHarness("http://api.test");

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.selectProjectForNewThread("project-2");
    });

    assert.deepEqual(harness.routeUpdates, [
      {
        projectId: "project-2",
        threadId: null,
      },
    ]);
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-2",
    );
  } finally {
    harness.unmount();
  }
});

test("selectProjectThread writes project and thread together without clearing documents", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const harness = renderProjectRouteActionsHarness("http://api.test");

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.selectProjectThread("project-2", "thread-2");
    });

    assert.deepEqual(harness.routeUpdates, [
      {
        projectId: "project-2",
        threadId: "thread-2",
      },
    ]);
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-2",
    );
  } finally {
    harness.unmount();
  }
});

test("selectProjectForVisibleScope applies only to the captured visible project scope", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const harness = renderProjectRouteActionsHarness(apiUrl, "project-a");

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    harness.rerender(apiUrl, "project-b");

    const updateCount = harness.routeUpdates.length;
    await act(async () => {
      await harness.controls.selectProjectForVisibleScope("project-created", {
        apiUrl,
        projectId: "project-a",
      });
    });

    assert.equal(harness.routeUpdates.length, updateCount);
    assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
  } finally {
    harness.unmount();
  }
});

test("applyProjectDeleteRouteFallback selects the fallback project for the visible route", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: "project-a", projects: {} });
  const apiUrl = "http://api.test";
  const routeWrite = createDeferred<void>();
  let harness!: ReturnType<typeof renderProjectRouteActionsHarness>;
  harness = renderProjectRouteActionsHarness(apiUrl, "project-a", {
    onRouteUpdate: async () => {
      await routeWrite.promise;
    },
  });

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let fallbackRequest: Promise<void> | undefined;
    await act(async () => {
      fallbackRequest = harness.controls.applyProjectDeleteRouteFallback({
        deletedProjectId: "project-a",
        fallbackProjectId: "project-b",
        requestApiUrl: apiUrl,
        visibleProjectIdAtRequest: "project-a",
      });
    });
    await waitFor(() => {
      assert.equal(harness.routeUpdates.length, 1);
    });

    harness.rerender(apiUrl, "project-b");

    await act(async () => {
      routeWrite.resolve();
      assert.ok(fallbackRequest);
      await fallbackRequest;
    });

    assert.deepEqual(harness.routeUpdates.at(-1), {
      documentIds: null,
      projectId: "project-b",
      threadId: null,
    });
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-b",
    );
  } finally {
    harness.unmount();
  }
});

test("applyProjectDeleteRouteFallback does not overwrite workspace after same-api project switch", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: "project-a", projects: {} });
  const apiUrl = "http://api.test";
  const routeWrite = createDeferred<void>();
  let routeWriteStarted = false;
  const harness = renderProjectRouteActionsHarness(apiUrl, "project-a", {
    onRouteUpdate: async () => {
      routeWriteStarted = true;
      await routeWrite.promise;
    },
  });

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let fallbackRequest: Promise<void> | undefined;
    await act(async () => {
      fallbackRequest = harness.controls.applyProjectDeleteRouteFallback({
        deletedProjectId: "project-a",
        fallbackProjectId: "project-b",
        requestApiUrl: apiUrl,
        visibleProjectIdAtRequest: "project-a",
      });
    });
    await waitFor(() => {
      assert.equal(routeWriteStarted, true);
    });

    useWorkspaceStateStore.setState({
      activeProjectId: "project-c",
      projects: {},
    });
    harness.rerender(apiUrl, "project-c");

    await act(async () => {
      routeWrite.resolve();
      assert.ok(fallbackRequest);
      await fallbackRequest;
    });

    assert.deepEqual(harness.routeUpdates.at(-1), {
      documentIds: null,
      projectId: "project-b",
      threadId: null,
    });
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-c",
    );
  } finally {
    harness.unmount();
  }
});
