import assert from "node:assert/strict";
import {
  createElement,
  useCallback,
  useEffect,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { render } from "@testing-library/react";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectRead } from "@/lib/backend-api";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { seedInitialWorkspaceQueryData } from "@/providers/query-client-provider";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  ChatRunRegistryProvider,
  useChatRunRegistryCommands,
  type ChatRunRegistryCommands,
} from "@/sections/chat/run/active-chat-run";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useProjectActions, type ProjectActions } from "./use-project-actions";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

const NOOP_PENDING_NEW_THREAD_SUBMISSION_RESET = () => undefined;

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

function initialWorkspaceData({
  activeProjectId,
  apiUrl,
  projectId,
}: ProjectActionHarnessProps): InitialWorkspaceData {
  return {
    activeProjectId,
    apiUrl,
    assistantId: "assistant-1",
    hasProjectIdQuery: true,
    projects: activeProjectId ? [projectFixture(activeProjectId)] : [],
    requestedProjectId: projectId ?? activeProjectId,
  };
}

function ProjectActionsProbe({
  onControls,
  onRunRegistry,
  onRouteState,
}: {
  onControls: (controls: ProjectActions) => void;
  onRunRegistry: (registry: ChatRunRegistryCommands) => void;
  onRouteState: (routeState: ReturnType<typeof useWorkspaceRouteState>) => void;
}) {
  const actions = useProjectActions();
  const runRegistry = useChatRunRegistryCommands();
  const routeState = useWorkspaceRouteState();

  useEffect(() => {
    onControls(actions);
  }, [actions, onControls]);

  useEffect(() => {
    onRunRegistry(runRegistry);
  }, [onRunRegistry, runRegistry]);

  useEffect(() => {
    onRouteState(routeState);
  }, [onRouteState, routeState]);

  return null;
}

function searchParamsForProps({
  activeProjectId,
  apiUrl,
  projectId,
}: ProjectActionHarnessProps) {
  const searchParams = new URLSearchParams();
  searchParams.set("apiUrl", apiUrl);
  const requestedProjectId = projectId ?? activeProjectId;
  if (requestedProjectId) {
    searchParams.set("projectId", requestedProjectId);
  }
  return searchParams;
}

export function renderProjectActionsHarness(
  initialProps: ProjectActionHarnessProps,
) {
  const queryClient = createTestQueryClient();
  seedInitialWorkspaceQueryData(
    queryClient,
    initialWorkspaceData(initialProps),
  );
  let controls: ProjectActions | null = null;
  let runRegistry: ChatRunRegistryCommands | null = null;
  let latestRouteState: ReturnType<typeof useWorkspaceRouteState> | null = null;
  const urlUpdates: UrlUpdateEvent[] = [];
  const observeControls = (nextControls: ProjectActions) => {
    controls = nextControls;
  };
  const observeRunRegistry = (nextRegistry: ChatRunRegistryCommands) => {
    runRegistry = nextRegistry;
  };
  const observeRouteState = (
    routeState: ReturnType<typeof useWorkspaceRouteState>,
  ) => {
    latestRouteState = routeState;
  };

  function ProjectActionsHarness({
    props,
  }: {
    props: ProjectActionHarnessProps;
  }) {
    const [searchParams, setSearchParams] = useState(() =>
      searchParamsForProps(props),
    );

    useEffect(() => {
      setSearchParams(searchParamsForProps(props));
    }, [props]);

    const handleUrlUpdate = useCallback((event: UrlUpdateEvent) => {
      urlUpdates.push(event);
      setSearchParams(new URLSearchParams(event.searchParams));
    }, []);

    return createElement(
      OptionalChildrenNuqsTestingAdapter,
      {
        hasMemory: true,
        onUrlUpdate: handleUrlUpdate,
        searchParams,
      },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          SearchParamsContext.Provider,
          { value: searchParams },
          createElement(
            WorkspaceScopeProvider,
            null,
            createElement(
              ChatRunRegistryProvider,
              null,
              createElement(
                WorkspaceNavigationProvider,
                {
                  resetPendingNewThreadSubmission:
                    NOOP_PENDING_NEW_THREAD_SUBMISSION_RESET,
                },
                createElement(ProjectActionsProbe, {
                  onControls: observeControls,
                  onRunRegistry: observeRunRegistry,
                  onRouteState: observeRouteState,
                }),
              ),
            ),
          ),
        ),
      ),
    );
  }

  const view = render(
    createElement(ProjectActionsHarness, { props: initialProps }),
  );

  return {
    queryClient,
    urlUpdates,
    get controls() {
      assert.ok(controls);
      return controls;
    },
    get routeState() {
      assert.ok(latestRouteState);
      return latestRouteState;
    },
    get runRegistry() {
      assert.ok(runRegistry);
      return runRegistry;
    },
    rerenderActions: (props: ProjectActionHarnessProps) => {
      seedInitialWorkspaceQueryData(queryClient, initialWorkspaceData(props));
      view.rerender(createElement(ProjectActionsHarness, { props }));
    },
    unmount: view.unmount,
  };
}
