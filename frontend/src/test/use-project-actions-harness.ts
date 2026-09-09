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
import { render } from "@testing-library/react";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectRead } from "@/lib/api/backend";
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";
import { NextSearchParamsTestProvider } from "@/test/next-search-params-provider";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope-provider";
import {
  WorkspaceNavigationProvider,
  useWorkspaceNavigation,
  useWorkspaceNavigationPresentation,
  type NavigationPresentation,
} from "@/sections/workspace/workspace-navigation";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useUploadTargetProject } from "@/sections/pdf-viewer/upload/use-upload-target-project";
import {
  ProjectActionsProvider,
  useProjectActions,
  type ProjectActions,
} from "@/hooks/use-project-actions";
import {
  SessionCleanupProvider,
  type SessionCleanupActions,
} from "@/sections/chat/runtime/session-chat-runtime";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

type EnsureUploadProjectId = (file: File) => Promise<string | null>;

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

export interface ProjectActionHarnessProps {
  activeProjectId: string;
  apiUrl: string;
  projectId?: string;
  runtimeActions?: SessionCleanupActions;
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
  onControls,
  onNavigation,
  onPresentation,
  onRouteState,
}: {
  onControls: (controls: ProjectActions) => void;
  onNavigation: (navigation: ReturnType<typeof useWorkspaceNavigation>) => void;
  onPresentation: (presentation: NavigationPresentation) => void;
  onRouteState: (routeState: ReturnType<typeof useWorkspaceRouteState>) => void;
}) {
  const actions = useProjectActions();
  const navigation = useWorkspaceNavigation();
  const presentation = useWorkspaceNavigationPresentation();
  const routeState = useWorkspaceRouteState();

  useEffect(() => {
    onControls(actions);
  }, [actions, onControls]);

  useEffect(() => {
    onNavigation(navigation);
  }, [navigation, onNavigation]);

  useEffect(() => {
    onPresentation(presentation);
  }, [onPresentation, presentation]);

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
  onEnsureUploadProjectId,
}: {
  onEnsureUploadProjectId: (ensureUploadProjectId: EnsureUploadProjectId) => void;
}) {
  const { ensureProjectByName } = useProjectActions();
  const { activeProjectId } = useWorkspaceScope();
  const ensureUploadProjectId = useUploadTargetProject({
    ensureProjectByName,
    projectId: activeProjectId,
  });

  useEffect(() => {
    onEnsureUploadProjectId(ensureUploadProjectId);
  }, [ensureUploadProjectId, onEnsureUploadProjectId]);
  return null;
}

function searchParamsForProps({
  activeProjectId,
  projectId,
}: ProjectActionHarnessProps) {
  const searchParams = new URLSearchParams();
  const requestedProjectId = projectId ?? activeProjectId;
  if (requestedProjectId) {
    searchParams.set("projectId", requestedProjectId);
  }
  return searchParams;
}

const defaultRuntimeActions: SessionCleanupActions = {
  detachProjectReaders: () => undefined,
  detachThreadReader: () => undefined,
};

export function renderProjectActionsHarness(
  initialProps: ProjectActionHarnessProps,
) {
  const queryClient = createTestQueryClient();
  installWorkspaceQueryFixture(queryClient, initialWorkspaceData(initialProps));
  let controls: ProjectActions | null = null;
  let secondaryControls: ProjectActions | null = null;
  let ensureUploadProjectId: EnsureUploadProjectId | null = null;
  let latestNavigation: ReturnType<typeof useWorkspaceNavigation> | null = null;
  let latestPresentation: NavigationPresentation | null = null;
  let latestRouteState: ReturnType<typeof useWorkspaceRouteState> | null = null;
  const urlUpdates: UrlUpdateEvent[] = [];
  const observeControls = (nextControls: ProjectActions) => {
    controls = nextControls;
  };
  const observeSecondaryControls = (nextControls: ProjectActions) => {
    secondaryControls = nextControls;
  };
  const observeEnsureUploadProjectId = (
    nextEnsureUploadProjectId: EnsureUploadProjectId,
  ) => {
    ensureUploadProjectId = nextEnsureUploadProjectId;
  };
  const observeNavigation = (
    navigation: ReturnType<typeof useWorkspaceNavigation>,
  ) => {
    latestNavigation = navigation;
  };
  const observePresentation = (presentation: NavigationPresentation) => {
    latestPresentation = presentation;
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
      // eslint-disable-next-line react-hooks/set-state-in-effect -- rerendering harness props intentionally replaces its in-memory URL.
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
        // Nuqs 2.9 resets during render, including memory updates with live subscribers.
        resetUrlUpdateQueueOnMount: false,
        onUrlUpdate: handleUrlUpdate,
        searchParams,
      },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          NextSearchParamsTestProvider,
          { searchParams },
          createElement(
            WorkspaceScopeProvider,
            { apiUrl: props.apiUrl },
            createElement(
              WorkspaceNavigationProvider,
              null,
              createElement(
                SessionCleanupProvider,
                { actions: props.runtimeActions ?? defaultRuntimeActions },
                createElement(
                  ProjectActionsProvider,
                  null,
                  createElement(ProjectActionsProbe, {
                    onControls: observeControls,
                    onNavigation: observeNavigation,
                    onPresentation: observePresentation,
                    onRouteState: observeRouteState,
                  }),
                  createElement(SecondaryProjectActionsProbe, {
                    onControls: observeSecondaryControls,
                  }),
                  createElement(UploadRuntimeProjectProbe, {
                    onEnsureUploadProjectId: observeEnsureUploadProjectId,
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
    get presentation() {
      assert.ok(latestPresentation);
      return latestPresentation;
    },
    get navigation() {
      assert.ok(latestNavigation);
      return latestNavigation;
    },
    get secondaryControls() {
      assert.ok(secondaryControls);
      return secondaryControls;
    },
    get ensureUploadProjectId() {
      assert.ok(ensureUploadProjectId);
      return ensureUploadProjectId;
    },
    rerenderActions: (props: ProjectActionHarnessProps) => {
      installWorkspaceQueryFixture(queryClient, initialWorkspaceData(props));
      view.rerender(createElement(ProjectActionsHarness, { props }));
    },
    unmount: view.unmount,
  };
}
