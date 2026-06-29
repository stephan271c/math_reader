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
}: {
  apiUrl: string;
  onControls: (controls: ProjectRouteActions) => void;
  onRouteUpdate: (routeState: ProjectScopedRouteState) => Promise<void> | void;
}) {
  const actions = useProjectRouteActions({
    apiUrl,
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

function renderProjectRouteActionsHarness(apiUrl: string) {
  const routeUpdates: ProjectScopedRouteState[] = [];
  let controls: ProjectRouteActions | null = null;

  const renderElement = (nextApiUrl: string) =>
    createElement(ProjectRouteActionsProbe, {
      apiUrl: nextApiUrl,
      onControls: (nextControls) => {
        controls = nextControls;
      },
      onRouteUpdate: (routeState) => {
        routeUpdates.push(routeState);
      },
    });

  const view = render(renderElement(apiUrl));

  return {
    routeUpdates,
    get controls() {
      assert.ok(controls);
      return controls;
    },
    rerender: (nextApiUrl: string) => {
      view.rerender(renderElement(nextApiUrl));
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

test("selectProjectForVisibleApi applies only to the current visible api", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrlA = "http://api-a.test";
  const apiUrlB = "http://api-b.test";
  const harness = renderProjectRouteActionsHarness(apiUrlA);

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let applied = false;
    await act(async () => {
      applied = await harness.controls.selectProjectForVisibleApi(
        "project-a",
        apiUrlA,
      );
    });

    assert.equal(applied, true);
    assert.deepEqual(harness.routeUpdates.at(-1), {
      documentIds: null,
      projectId: "project-a",
      threadId: null,
    });
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-a",
    );

    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
    harness.rerender(apiUrlB);

    await waitFor(() => {
      assert.ok(harness.controls);
    });
    const updateCount = harness.routeUpdates.length;
    await act(async () => {
      applied = await harness.controls.selectProjectForVisibleApi(
        "project-stale",
        apiUrlA,
      );
    });

    assert.equal(applied, false);
    assert.equal(harness.routeUpdates.length, updateCount);
    assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
  } finally {
    harness.unmount();
  }
});
