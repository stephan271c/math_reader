"use client";

import {
  createContext,
  use,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "next/navigation";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { isApiErrorCode } from "@/lib/api-errors";
import type { ProjectRead } from "@/lib/backend-api";
import { getChatThreadForApi } from "@/lib/chat-api";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { findCachedChatThread } from "@/lib/thread-list-cache";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  ChatActionControllerProvider,
  useCreateWorkspaceChatActionController,
} from "@/sections/chat/run/chat-action-controller-context";
import type { ChatRunScope } from "@/sections/chat/run/chat-run-transport";
import {
  INITIAL_NAVIGATION_PRESENTATION,
  WorkspaceNavigationCoordinator,
  transitionNavigationPresentation,
  type NavigationPresentation,
  type ProjectDeleteCapture,
  type ProjectSelectionCapture,
  type VisibleWorkspaceScope,
  type WorkspaceNavigationCoordinatorPorts,
} from "@/sections/workspace/workspace-navigation-coordinator";
import { createWorkspaceNavigationRouteAdapter } from "@/sections/workspace/workspace-navigation-route-adapter";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";

export type {
  NavigationPresentation,
  SelectedProjectDetailContent,
  SelectedProjectHighlightedTab,
  VisibleWorkspaceScope,
} from "@/sections/workspace/workspace-navigation-coordinator";

export type ChatThreadNavigationPort = (
  nextThreadId: string,
  commit: () => Promise<void>,
) => unknown;

type ProjectSelectionIntentInput =
  | { type: "none" }
  | {
      requestApiUrl: string;
      type: "select-created-project" | "select-ensured-project";
    };

type WorkspaceNavigationCommands = {
  afterProjectSelected: (
    project: ProjectRead,
    capture: ProjectSelectionCapture | null,
  ) => Promise<void>;
  captureProjectDelete: (input: {
    deletedProjectId: string;
  }) => ProjectDeleteCapture;
  captureProjectSelection: (
    input: ProjectSelectionIntentInput,
  ) => ProjectSelectionCapture | null;
  clearThreadForCurrentProject: () => Promise<void>;
  clearThreadForDeletedThread: (input: {
    projectId: string;
    threadId: string;
  }) => Promise<void>;
  completeProjectDelete: (input: {
    capture: ProjectDeleteCapture;
    fallbackProjectId: string | null;
  }) => Promise<void>;
  normalizeActiveProjectRoute: (input: {
    activeProjectId: string;
    requestedProjectId: string;
  }) => Promise<void>;
  openProjectDocuments: () => void;
  repairSelectedThreadProject: (input: {
    projectId: string;
    threadId: string;
  }) => Promise<void>;
  returnToProjectList: () => void;
  selectProject: (projectId: string) => Promise<void>;
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
  selectThreadById: (threadId: string) => void;
  setSelectedDocumentIds: (input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }) => Promise<void>;
  showProjectThreadHistory: () => void;
  startNewChatFromHeader: () => void;
  startNewThreadInProject: (projectId: string) => Promise<void>;
};

const WorkspaceNavigationCommandContext = createContext<
  WorkspaceNavigationCommands | undefined
>(undefined);
const WorkspaceNavigationPresentationContext = createContext<
  NavigationPresentation | undefined
>(undefined);

export function WorkspaceNavigationProvider({
  children,
  onChatThreadNavigation,
}: {
  children?: ReactNode;
  onChatThreadNavigation?: ChatThreadNavigationPort;
}) {
  const queryClient = useQueryClient();
  const searchParams = useSearchParams();
  const {
    activeProjectId,
    apiUrl,
    projects,
    projectsQuery,
    requestedProjectId,
    selectedThread,
    selectedThreadAuthoritative,
    selectedThreadError,
    threadId,
  } = useWorkspaceScope();
  const { setProjectScopedRouteState } = useWorkspaceRouteState();
  const visibleRoute = useMemo<VisibleWorkspaceScope>(
    () => ({
      apiUrl,
      projectId: requestedProjectId,
      threadId: threadId ?? null,
    }),
    [apiUrl, requestedProjectId, threadId],
  );
  const pruneWorkspaceProjects = useWorkspaceStateStore(
    (state) => state.pruneProjects,
  );
  const setWorkspaceActiveProjectId = useWorkspaceStateStore(
    (state) => state.setActiveProjectId,
  );
  const settledProjectId = searchParams.get("projectId") ?? "";
  const [presentation, dispatchPresentation] = useReducer(
    transitionNavigationPresentation,
    INITIAL_NAVIGATION_PRESENTATION,
  );
  const routeAdapter = useMemo(
    () => createWorkspaceNavigationRouteAdapter(setProjectScopedRouteState),
    [setProjectScopedRouteState],
  );
  const coordinatorRef = useRef<WorkspaceNavigationCoordinator | null>(null);
  const onChatThreadNavigationRef = useLatestRef(onChatThreadNavigation);

  const requestThreadNavigation = useCallback(
    (sourceScope: ChatRunScope & { threadId: null }, nextThreadId: string) => {
      const commit = async () => {
        await coordinatorRef.current?.selectProjectThread(
          sourceScope.projectId,
          nextThreadId,
        );
      };
      const interceptNavigation = onChatThreadNavigationRef.current;
      void (interceptNavigation
        ? interceptNavigation(nextThreadId, commit)
        : commit());
    },
    [onChatThreadNavigationRef],
  );
  const chatActionControllerContext = useCreateWorkspaceChatActionController({
    initialScope: {
      apiUrl,
      projectId: requestedProjectId,
      threadId: threadId ?? null,
    },
    requestThreadNavigation,
  });
  const coordinatorPorts = useMemo<WorkspaceNavigationCoordinatorPorts>(
    () => ({
      commitRoute: routeAdapter.commit,
      logFailure: logApiError,
      readLatestRoute: () => visibleRoute,
      resetChatSurface: () =>
        chatActionControllerContext.controller.resetForNewChat(),
      resolveThreadProjectId: async (requestApiUrl, requestThreadId) => {
        const cachedThread = findCachedChatThread(
          queryClient,
          requestApiUrl,
          requestThreadId,
        );
        if (cachedThread) {
          return cachedThread.project_id;
        }
        const thread = await queryClient.fetchQuery({
          queryKey: queryKeys.chatThread(requestApiUrl, requestThreadId),
          queryFn: ({ signal }) =>
            getChatThreadForApi(requestApiUrl, requestThreadId, { signal }),
          staleTime: 0,
        });
        return thread.project_id;
      },
      transitionPresentation: dispatchPresentation,
    }),
    [
      chatActionControllerContext.controller,
      queryClient,
      routeAdapter.commit,
      visibleRoute,
    ],
  );
  const [coordinator] = useState(
    () => new WorkspaceNavigationCoordinator(coordinatorPorts),
  );
  useLayoutEffect(() => {
    coordinator.updatePorts(coordinatorPorts);
    coordinatorRef.current = coordinator;
    return () => {
      coordinatorRef.current = null;
    };
  }, [coordinator, coordinatorPorts]);

  const commands = useMemo<WorkspaceNavigationCommands>(
    () => ({
      afterProjectSelected: async (project, capture) => {
        await coordinator.completeProjectSelection(project, capture);
      },
      captureProjectDelete: ({ deletedProjectId }) =>
        coordinator.captureProjectDelete(deletedProjectId),
      captureProjectSelection: (input) =>
        input.type === "none"
          ? null
          : coordinator.captureProjectSelection({
              kind: input.type,
              requestApiUrl: input.requestApiUrl,
            }),
      clearThreadForCurrentProject: async () => {
        await coordinator.clearThreadForCurrentProject();
      },
      clearThreadForDeletedThread: async (input) => {
        await coordinator.clearThreadForDeletedThread(input);
      },
      completeProjectDelete: async ({ capture, fallbackProjectId }) => {
        await coordinator.completeProjectDelete(capture, fallbackProjectId);
      },
      normalizeActiveProjectRoute: async (input) => {
        await coordinator.normalizeActiveProjectRoute(input);
      },
      openProjectDocuments: () => coordinator.openProjectDocuments(),
      repairSelectedThreadProject: async (input) => {
        await coordinator.repairSelectedThreadProject(input);
      },
      returnToProjectList: () => coordinator.returnToProjectList(),
      selectProject: async (projectId) => {
        await coordinator.selectProject(projectId);
      },
      selectProjectThread: async (projectId, nextThreadId) => {
        await coordinator.selectProjectThread(projectId, nextThreadId);
      },
      selectThreadById: (nextThreadId) => {
        void coordinator.selectThreadById(nextThreadId);
      },
      setSelectedDocumentIds: async (input) => {
        await coordinator.syncSelectedDocumentIds(input);
      },
      showProjectThreadHistory: () => coordinator.showProjectThreadHistory(),
      startNewChatFromHeader: () => {
        void coordinator.startNewChat(requestedProjectId);
      },
      startNewThreadInProject: async (projectId) => {
        await coordinator.startNewThreadInProject(projectId);
      },
    }),
    [coordinator, requestedProjectId],
  );

  useEffect(() => {
    if (projectsQuery.data === undefined) {
      return;
    }
    const validProjectIds = projects.map((project) => project.id);
    pruneWorkspaceProjects(validProjectIds);
  }, [projects, projectsQuery.data, pruneWorkspaceProjects]);

  useEffect(() => {
    if (
      projectsQuery.data === undefined ||
      settledProjectId !== requestedProjectId ||
      requestedProjectId !== activeProjectId
    ) {
      return;
    }
    // Preference bootstraps an empty route, then follows only the settled visible route.
    setWorkspaceActiveProjectId(requestedProjectId || null);
  }, [
    activeProjectId,
    projectsQuery.data,
    requestedProjectId,
    settledProjectId,
    setWorkspaceActiveProjectId,
  ]);

  useEffect(() => {
    if (
      projectsQuery.data === undefined ||
      requestedProjectId === activeProjectId
    ) {
      return;
    }
    void coordinator.normalizeActiveProjectRoute({
      activeProjectId,
      requestedProjectId,
    });
  }, [activeProjectId, coordinator, projectsQuery.data, requestedProjectId]);

  useEffect(() => {
    if (!threadId || !selectedThreadAuthoritative) {
      return;
    }

    if (isApiErrorCode(selectedThreadError, "chat_thread_not_found")) {
      void coordinator.clearThreadForCurrentProject();
      return;
    }

    if (!selectedThread || selectedThread.project_id === requestedProjectId) {
      return;
    }

    void coordinator.repairSelectedThreadProject({
      projectId: selectedThread.project_id,
      threadId: selectedThread.id,
    });
  }, [
    coordinator,
    requestedProjectId,
    selectedThread,
    selectedThreadAuthoritative,
    selectedThreadError,
    threadId,
  ]);

  return (
    <ChatActionControllerProvider value={chatActionControllerContext}>
      <WorkspaceNavigationCommandContext.Provider value={commands}>
        <WorkspaceNavigationPresentationContext.Provider value={presentation}>
          {children}
        </WorkspaceNavigationPresentationContext.Provider>
      </WorkspaceNavigationCommandContext.Provider>
    </ChatActionControllerProvider>
  );
}

export function useWorkspaceNavigation() {
  const context = use(WorkspaceNavigationCommandContext);
  if (!context) {
    throw new Error(
      "useWorkspaceNavigation must be used within a WorkspaceNavigationProvider",
    );
  }
  return context;
}

export function useWorkspaceNavigationPresentation() {
  const context = use(WorkspaceNavigationPresentationContext);
  if (!context) {
    throw new Error(
      "useWorkspaceNavigationPresentation must be used within a WorkspaceNavigationProvider",
    );
  }
  return context;
}
