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
import {
  WorkspaceScopeProvider,
  useWorkspaceScope,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  ChatRunRegistryProvider,
  useChatRunRegistryCommands,
  type ChatRunRegistryCommands,
} from "@/sections/chat/run/active-chat-run";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useUploadTargetProject } from "@/sections/pdf-viewer/upload/use-upload-target-project";
import {
  ProjectActionsProvider,
  useProjectActions,
  type ProjectActions,
} from "./use-project-actions";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

type GetUploadProjectId = (file: File) => Promise<string | null>;

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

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

function SecondaryProjectActionsProbe({
  onControls,
}: {
  onControls: (controls: ProjectActions) => void;
}) {
  const actions = useProjectActions();
  useEffect(() => {
    onControls(actions);
  }, [actions, onControls]);
  return null;
}

function UploadRuntimeProjectProbe({
  onGetUploadProjectId,
}: {
  onGetUploadProjectId: (getUploadProjectId: GetUploadProjectId) => void;
}) {
  const { ensureProjectByName } = useProjectActions();
  const { activeProjectId, apiUrl } = useWorkspaceScope();
  const getUploadProjectId = useUploadTargetProject({
    apiUrl,
    ensureProjectByName,
    projectId: activeProjectId,
  });

  useEffect(() => {
    onGetUploadProjectId(getUploadProjectId);
  }, [getUploadProjectId, onGetUploadProjectId]);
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
  let secondaryControls: ProjectActions | null = null;
  let getUploadProjectId: GetUploadProjectId | null = null;
  let runRegistry: ChatRunRegistryCommands | null = null;
  let latestRouteState: ReturnType<typeof useWorkspaceRouteState> | null = null;
  const urlUpdates: UrlUpdateEvent[] = [];
  const observeControls = (nextControls: ProjectActions) => {
    controls = nextControls;
  };
  const observeSecondaryControls = (nextControls: ProjectActions) => {
    secondaryControls = nextControls;
  };
  const observeGetUploadProjectId = (
    nextGetUploadProjectId: GetUploadProjectId,
  ) => {
    getUploadProjectId = nextGetUploadProjectId;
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
                null,
                createElement(
                  ProjectActionsProvider,
                  null,
                  createElement(ProjectActionsProbe, {
                    onControls: observeControls,
                    onRunRegistry: observeRunRegistry,
                    onRouteState: observeRouteState,
                  }),
                  createElement(SecondaryProjectActionsProbe, {
                    onControls: observeSecondaryControls,
                  }),
                  createElement(UploadRuntimeProjectProbe, {
                    onGetUploadProjectId: observeGetUploadProjectId,
                  }),
                ),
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
    get secondaryControls() {
      assert.ok(secondaryControls);
      return secondaryControls;
    },
    get getUploadProjectId() {
      assert.ok(getUploadProjectId);
      return getUploadProjectId;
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
