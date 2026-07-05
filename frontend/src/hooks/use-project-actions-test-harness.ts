import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";

import { useProjectActions, type ProjectActions } from "./use-project-actions";
import type {
  ProjectScopedRouteState,
  ProjectScopedRouteStateUpdate,
  WorkspaceRouteValues,
  useWorkspaceRouteState,
} from "./use-workspace-route-state";
import type { ProjectRead } from "@/lib/backend-api";

type SetProjectScopedRouteState = ReturnType<
  typeof useWorkspaceRouteState
>["setProjectScopedRouteState"];

export type RouteUpdateHandler = (
  routeState: ProjectScopedRouteStateUpdate,
) => Promise<URLSearchParams | void> | URLSearchParams | void;

export interface ProjectActionHarnessProps {
  activeProjectId: string;
  apiUrl: string;
  projectId?: string;
}

export function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
}

export function createDeferred<T>() {
  let resolve: (value: T | PromiseLike<T>) => void = () => undefined;
  let reject: (reason?: unknown) => void = () => undefined;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

export function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function ProjectActionsProbe({
  activeProjectId,
  apiUrl,
  projectId,
  onControls,
  onRouteUpdate,
}: ProjectActionHarnessProps & {
  onControls: (controls: ProjectActions) => void;
  onRouteUpdate: RouteUpdateHandler;
}) {
  const setProjectScopedRouteState: SetProjectScopedRouteState = async (
    routeState,
  ) => {
    return (await onRouteUpdate(routeState)) ?? new URLSearchParams();
  };
  const actions = useProjectActions({
    activeProjectId,
    apiUrl,
    projectId: projectId ?? activeProjectId,
    setProjectScopedRouteState,
  });

  useEffect(() => {
    onControls(actions);
  }, [actions, onControls]);

  return null;
}

export function renderProjectActionsHarness(
  initialProps: ProjectActionHarnessProps,
  options: { onRouteUpdate?: RouteUpdateHandler } = {},
) {
  const queryClient = createTestQueryClient();
  const routeUpdates: ProjectScopedRouteState[] = [];
  let currentRouteState: WorkspaceRouteValues = {
    apiUrl: initialProps.apiUrl,
    assistantId: "assistant-1",
    documentIds: [],
    projectId: initialProps.projectId ?? initialProps.activeProjectId,
    threadId: null,
  };
  let controls: ProjectActions | null = null;

  const renderElement = (props: ProjectActionHarnessProps) =>
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(ProjectActionsProbe, {
        ...props,
        onControls: (nextControls) => {
          controls = nextControls;
        },
        onRouteUpdate: (routeStateUpdate) => {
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
          return options.onRouteUpdate?.(routeState);
        },
      }),
    );

  const view = render(renderElement(initialProps));

  return {
    queryClient,
    routeUpdates,
    get controls() {
      assert.ok(controls);
      return controls;
    },
    rerenderActions: (props: ProjectActionHarnessProps) => {
      currentRouteState = {
        ...currentRouteState,
        apiUrl: props.apiUrl,
        projectId: props.projectId ?? props.activeProjectId,
      };
      view.rerender(renderElement(props));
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
