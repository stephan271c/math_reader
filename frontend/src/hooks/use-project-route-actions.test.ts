import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import {
  type ComponentProps,
  type ComponentType,
  type ReactNode,
  createElement,
  useCallback,
  useEffect,
  useState,
} from "react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { act, render, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  useProjectRouteActions,
  type ProjectRouteActions,
} from "./use-project-route-actions";
import {
  useWorkspaceRouteState,
  type ProjectScopedRouteState,
  type ProjectScopedRouteStateUpdate,
  type WorkspaceRouteValues,
} from "./use-workspace-route-state";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

function ProjectRouteActionsProbe({
  apiUrl,
  onControls,
  onRouteUpdate,
  projectId,
  resolveThreadProjectId,
}: {
  apiUrl: string;
  onControls: (controls: ProjectRouteActions) => void;
  onRouteUpdate: (
    routeStateUpdate: ProjectScopedRouteStateUpdate,
  ) => Promise<void> | void;
  projectId: string;
  resolveThreadProjectId?: (
    threadId: string,
  ) => Promise<string | null> | string | null;
}) {
  const actions = useProjectRouteActions({
    apiUrl,
    resolveThreadProjectId,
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
    resolveThreadProjectId?: (
      threadId: string,
    ) => Promise<string | null> | string | null;
  } = {},
) {
  const routeUpdates: ProjectScopedRouteState[] = [];
  let currentRouteState: WorkspaceRouteValues = {
    apiUrl,
    assistantId: "assistant-1",
    documentIds: [],
    projectId,
    threadId: null,
  };
  let controls: ProjectRouteActions | null = null;

  const renderElement = (nextApiUrl: string, nextProjectId = projectId) =>
    createElement(ProjectRouteActionsProbe, {
      apiUrl: nextApiUrl,
      onControls: (nextControls) => {
        controls = nextControls;
      },
      onRouteUpdate: async (routeStateUpdate) => {
        const routeState =
          typeof routeStateUpdate === "function"
            ? routeStateUpdate(currentRouteState)
            : routeStateUpdate;
        if (!hasProjectScopedRouteStateChange(routeState)) {
          return;
        }
        routeUpdates.push(routeState);
        currentRouteState = applyRouteStateUpdate(
          currentRouteState,
          routeState,
        );
        await options.onRouteUpdate?.(routeState);
      },
      projectId: nextProjectId,
      resolveThreadProjectId: options.resolveThreadProjectId,
    });

  const view = render(renderElement(apiUrl));

  return {
    routeUpdates,
    get controls() {
      assert.ok(controls);
      return controls;
    },
    rerender: (nextApiUrl: string, nextProjectId = projectId) => {
      currentRouteState = {
        ...currentRouteState,
        apiUrl: nextApiUrl,
        projectId: nextProjectId,
      };
      view.rerender(renderElement(nextApiUrl, nextProjectId));
    },
    unmount: view.unmount,
  };
}

function hasProjectScopedRouteStateChange(
  routeState: ProjectScopedRouteState,
): boolean {
  return (
    routeState.documentIds !== undefined ||
    routeState.projectId !== undefined ||
    routeState.threadId !== undefined
  );
}

function applyRouteStateUpdate(
  currentRouteState: WorkspaceRouteValues,
  routeState: ProjectScopedRouteState,
): WorkspaceRouteValues {
  return {
    ...currentRouteState,
    documentIds:
      routeState.documentIds === undefined
        ? currentRouteState.documentIds
        : (routeState.documentIds ?? []),
    projectId:
      routeState.projectId === undefined
        ? currentRouteState.projectId
        : (routeState.projectId ?? ""),
    threadId:
      routeState.threadId === undefined
        ? currentRouteState.threadId
        : routeState.threadId,
  };
}

function ProjectRouteActionsNuqsProbe({
  onControls,
  resolveThreadProjectId,
}: {
  onControls: (controls: ProjectRouteActions) => void;
  resolveThreadProjectId?: (
    threadId: string,
  ) => Promise<string | null> | string | null;
}) {
  const routeState = useWorkspaceRouteState();
  const actions = useProjectRouteActions({
    apiUrl: routeState.apiUrl,
    resolveThreadProjectId,
    visibleProjectId: routeState.projectId,
    setProjectScopedRouteState: routeState.setProjectScopedRouteState,
  });

  useEffect(() => {
    onControls(actions);
  }, [actions, onControls]);

  return null;
}

function ProjectRouteActionsNuqsHarness({
  initialSearchParams,
  onControls,
  onUrlUpdate,
  resolveThreadProjectId,
}: {
  initialSearchParams: string;
  onControls: (controls: ProjectRouteActions) => void;
  onUrlUpdate: (event: UrlUpdateEvent) => void;
  resolveThreadProjectId?: (
    threadId: string,
  ) => Promise<string | null> | string | null;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );
  const handleUrlUpdate = useCallback(
    (event: UrlUpdateEvent) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    [onUrlUpdate],
  );

  return createElement(
    OptionalChildrenNuqsTestingAdapter,
    {
      hasMemory: true,
      onUrlUpdate: handleUrlUpdate,
      searchParams,
    },
    createElement(
      SearchParamsContext.Provider,
      { value: searchParams },
      createElement(ProjectRouteActionsNuqsProbe, {
        onControls,
        resolveThreadProjectId,
      }),
    ),
  );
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

test("older delayed thread-id selection cannot overwrite a newer route transaction", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const olderThreadProject = createDeferred<string | null>();
  const harness = renderProjectRouteActionsHarness("http://api.test", "", {
    resolveThreadProjectId: (threadId) => {
      if (threadId === "thread-old") {
        return olderThreadProject.promise;
      }
      return "project-new";
    },
  });

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let olderRequest: Promise<unknown> | undefined;
    await act(async () => {
      olderRequest = harness.controls.selectThreadById("thread-old");
    });

    assert.deepEqual(harness.routeUpdates, []);

    await act(async () => {
      await harness.controls.selectProjectThread("project-new", "thread-new");
    });

    assert.deepEqual(harness.routeUpdates, [
      {
        projectId: "project-new",
        threadId: "thread-new",
      },
    ]);
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-new",
    );

    await act(async () => {
      olderThreadProject.resolve("project-old");
      assert.ok(olderRequest);
      await olderRequest;
    });

    assert.deepEqual(harness.routeUpdates, [
      {
        projectId: "project-new",
        threadId: "thread-new",
      },
    ]);
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-new",
    );
  } finally {
    harness.unmount();
  }
});

test("stale thread-id selection does not clear nuqs-managed route keys", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const olderThreadProject = createDeferred<string | null>();
  const initialSearchParams = new URLSearchParams({
    apiUrl: "http://api.test",
    assistantId: "assistant-1",
    documentIds: "document-1",
    projectId: "project-start",
    threadId: "thread-start",
  }).toString();
  const urlUpdates: string[] = [];
  let controls: ProjectRouteActions | null = null;
  const view = render(
    createElement(ProjectRouteActionsNuqsHarness, {
      initialSearchParams,
      onControls: (nextControls) => {
        controls = nextControls;
      },
      onUrlUpdate: (event) => {
        urlUpdates.push(event.queryString);
      },
      resolveThreadProjectId: (threadId) => {
        if (threadId === "thread-old") {
          return olderThreadProject.promise;
        }
        return "project-new";
      },
    }),
  );

  try {
    await waitFor(() => {
      assert.ok(controls);
    });

    let olderRequest: Promise<unknown> | undefined;
    await act(async () => {
      assert.ok(controls);
      olderRequest = controls.selectThreadById("thread-old");
    });

    await act(async () => {
      assert.ok(controls);
      await controls.selectProjectThread("project-new", "thread-new");
    });

    await act(async () => {
      olderThreadProject.resolve("project-old");
      assert.ok(olderRequest);
      await olderRequest;
    });

    const finalParams = new URLSearchParams(
      urlUpdates.at(-1) ?? initialSearchParams,
    );
    assert.equal(finalParams.get("apiUrl"), "http://api.test");
    assert.equal(finalParams.get("assistantId"), "assistant-1");
    assert.equal(finalParams.get("documentIds"), "document-1");
    assert.equal(finalParams.get("projectId"), "project-new");
    assert.equal(finalParams.get("threadId"), "thread-new");
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-new",
    );
  } finally {
    view.unmount();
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
  useWorkspaceStateStore.setState({
    activeProjectId: "project-a",
    projects: {},
  });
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
  useWorkspaceStateStore.setState({
    activeProjectId: "project-a",
    projects: {},
  });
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
