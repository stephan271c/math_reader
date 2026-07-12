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
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";
import {
  WorkspaceScopeProvider,
  useWorkspaceScope,
} from "@/sections/workspace/workspace-scope";
import {
  WorkspaceNavigationProvider,
  useWorkspaceNavigationPresentation,
  type NavigationPresentation,
} from "@/sections/workspace/workspace-navigation";
import {
  ChatRunRegistryProvider,
  useChatRunRegistryCommands,
  type ChatRunRegistryCommands,
} from "@/sections/chat/run/active-chat-run";
import { useChatActionController } from "@/sections/chat/run/chat-action-controller-context";
import type { ChatActionController } from "@/sections/chat/run/chat-action-controller";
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
}: ProjectActionHarnessProps): WorkspaceQueryFixture {
  return {
    activeProjectId,
    apiUrl,
    projects: activeProjectId ? [projectFixture(activeProjectId)] : [],
  };
}

function ProjectActionsProbe({
  onChatActionController,
  onControls,
  onPresentation,
  onRunRegistry,
  onRouteState,
}: {
  onChatActionController: (controller: ChatActionController) => void;
  onControls: (controls: ProjectActions) => void;
  onPresentation: (presentation: NavigationPresentation) => void;
  onRunRegistry: (registry: ChatRunRegistryCommands) => void;
  onRouteState: (routeState: ReturnType<typeof useWorkspaceRouteState>) => void;
}) {
  const actions = useProjectActions();
  const chatActionController = useChatActionController();
  const presentation = useWorkspaceNavigationPresentation();
  const runRegistry = useChatRunRegistryCommands();
  const routeState = useWorkspaceRouteState();

  useEffect(() => {
    onChatActionController(chatActionController);
  }, [chatActionController, onChatActionController]);

  useEffect(() => {
    onControls(actions);
  }, [actions, onControls]);

  useEffect(() => {
    onPresentation(presentation);
  }, [onPresentation, presentation]);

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
  installWorkspaceQueryFixture(queryClient, initialWorkspaceData(initialProps));
  let controls: ProjectActions | null = null;
  let chatActionController: ChatActionController | null = null;
  let secondaryControls: ProjectActions | null = null;
  let getUploadProjectId: GetUploadProjectId | null = null;
  let latestPresentation: NavigationPresentation | null = null;
  let runRegistry: ChatRunRegistryCommands | null = null;
  let latestRouteState: ReturnType<typeof useWorkspaceRouteState> | null = null;
  const urlUpdates: UrlUpdateEvent[] = [];
  const observeControls = (nextControls: ProjectActions) => {
    controls = nextControls;
  };
  const observeChatActionController = (controller: ChatActionController) => {
    chatActionController = controller;
  };
  const observeSecondaryControls = (nextControls: ProjectActions) => {
    secondaryControls = nextControls;
  };
  const observeGetUploadProjectId = (
    nextGetUploadProjectId: GetUploadProjectId,
  ) => {
    getUploadProjectId = nextGetUploadProjectId;
  };
  const observePresentation = (presentation: NavigationPresentation) => {
    latestPresentation = presentation;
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
                    onChatActionController: observeChatActionController,
                    onControls: observeControls,
                    onPresentation: observePresentation,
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
    get chatActionController() {
      assert.ok(chatActionController);
      return chatActionController;
    },
    get controls() {
      assert.ok(controls);
      return controls;
    },
    get routeState() {
      assert.ok(latestRouteState);
      return latestRouteState;
    },
    get presentation() {
      assert.ok(latestPresentation);
      return latestPresentation;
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
      installWorkspaceQueryFixture(queryClient, initialWorkspaceData(props));
      view.rerender(createElement(ProjectActionsHarness, { props }));
    },
    unmount: view.unmount,
  };
}
