"use client";

import {
  createContext,
  use,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  useWorkspaceRouteState,
  type ProjectScopedRouteState,
  type WorkspaceRouteValues,
} from "@/hooks/use-workspace-route-state";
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
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";

export type SelectedProjectDetailContent = "thread-history" | "documents";
export type SelectedProjectHighlightedTab = "chats" | "documents" | null;

export type SelectedProjectDetailState = {
  projectId: string;
  content: SelectedProjectDetailContent;
  highlightedTab: SelectedProjectHighlightedTab;
};

export type NavigationSidebarView = "projects" | "project-detail";

type WorkspaceNavigationContextValue = {
  afterProjectSelected: (
    project: ProjectRead,
    intent: ProjectSelectionIntent,
  ) => Promise<void>;
  prepareProjectDeleteFallbackForCurrentWorkspace: (input: {
    deletedProjectId: string;
  }) => (input: { fallbackProjectId: string | null }) => Promise<void>;
  prepareProjectSelectionIntent: (
    input: ProjectSelectionIntentInput,
  ) => ProjectSelectionIntent;
  clearThreadForCurrentProject: () => Promise<void>;
  clearThreadForDeletedThread: (input: {
    projectId: string;
    threadId: string;
  }) => Promise<void>;
  detailState: SelectedProjectDetailState | null;
  normalizeActiveProjectRoute: (input: {
    activeProjectId: string;
    requestedProjectId: string;
  }) => Promise<void>;
  openProjectDocuments: (projectId: string) => void;
  selectProject: (projectId: string) => Promise<void>;
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
  selectThreadById: (threadId: string) => void;
  setSelectedDocumentIds: (input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }) => Promise<void>;
  showProjectThreadHistory: (projectId: string) => void;
  sidebarView: NavigationSidebarView;
  startNewChatFromHeader: () => void;
  startNewThreadInProject: (projectId: string) => Promise<void>;
  returnToProjectList: () => void;
};

type ThreadRouteSelection = { projectId: string; threadId: string };
type VisibleProjectScope = {
  apiUrl: string;
  projectId: string;
};
export type VisibleWorkspaceScope = VisibleProjectScope & {
  threadId: string | null;
};
export type ChatThreadNavigationPort = (
  nextThreadId: string,
  commit: () => Promise<void>,
) => unknown;
type ProjectSelectionRequestScope = VisibleProjectScope;
export type ProjectSelectionIntent =
  | { type: "none" }
  | {
      requestApiUrl: string;
      requestScope: ProjectSelectionRequestScope;
      type: "select-created-project" | "select-ensured-project";
    };
export type ProjectSelectionIntentInput =
  | { type: "none" }
  | {
      requestApiUrl: string;
      type: "select-created-project" | "select-ensured-project";
    };

const WorkspaceNavigationContext = createContext<
  WorkspaceNavigationContextValue | undefined
>(undefined);

const NO_ROUTE_CHANGE: ProjectScopedRouteState = {};

export function WorkspaceNavigationProvider({
  children,
  onChatThreadNavigation,
}: {
  children?: ReactNode;
  onChatThreadNavigation?: ChatThreadNavigationPort;
}) {
  const queryClient = useQueryClient();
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
  const visibleRouteRef = useLatestRef({
    apiUrl,
    projectId: activeProjectId || requestedProjectId,
    threadId: threadId ?? null,
  });
  const pruneWorkspaceProjects = useWorkspaceStateStore(
    (state) => state.pruneProjects,
  );
  const setWorkspaceActiveProjectId = useWorkspaceStateStore(
    (state) => state.setActiveProjectId,
  );
  const resolveThreadProjectId = useCallback(
    async (threadId: string) => {
      const cachedThread = findCachedChatThread(queryClient, apiUrl, threadId);
      if (cachedThread) {
        return cachedThread.project_id;
      }
      const thread = await queryClient.fetchQuery({
        queryKey: queryKeys.chatThread(apiUrl, threadId),
        queryFn: ({ signal }) =>
          getChatThreadForApi(apiUrl, threadId, { signal }),
        staleTime: 0,
      });
      return thread.project_id;
    },
    [apiUrl, queryClient],
  );
  const [sidebarView, setSidebarView] =
    useState<NavigationSidebarView>("projects");
  const [detailState, setDetailState] =
    useState<SelectedProjectDetailState | null>(null);
  const transactionIdRef = useRef(0);
  const routeActionSequenceRef = useRef(0);

  const beginRouteAction = useCallback(() => {
    routeActionSequenceRef.current += 1;
    return routeActionSequenceRef.current;
  }, []);

  const isCurrentRouteAction = useCallback(
    (actionSequence: number) =>
      routeActionSequenceRef.current === actionSequence,
    [],
  );

  const beginTransaction = useCallback(() => {
    transactionIdRef.current += 1;
    beginRouteAction();
    return transactionIdRef.current;
  }, [beginRouteAction]);

  const isCurrentTransaction = useCallback(
    (candidateTransactionId: number) =>
      transactionIdRef.current === candidateTransactionId,
    [],
  );

  const writeProjectRoute = useCallback(
    async ({
      actionSequence,
      canCommitRoute,
      canCommitWorkspace,
      nextWorkspaceProjectId,
      routeState,
    }: {
      actionSequence?: number;
      canCommitRoute?: (currentRouteState: WorkspaceRouteValues) => boolean;
      canCommitWorkspace?: () => boolean;
      nextWorkspaceProjectId?: string | null;
      routeState: ProjectScopedRouteState;
    }) => {
      const routeActionSequence = actionSequence ?? beginRouteAction();
      let routeCommitted = false;
      await setProjectScopedRouteState((currentRouteState) => {
        if (!isCurrentRouteAction(routeActionSequence)) {
          return NO_ROUTE_CHANGE;
        }
        if (canCommitRoute && !canCommitRoute(currentRouteState)) {
          return NO_ROUTE_CHANGE;
        }
        routeCommitted = true;
        return routeState;
      });
      if (!routeCommitted || !isCurrentRouteAction(routeActionSequence)) {
        return false;
      }
      if (canCommitWorkspace && !canCommitWorkspace()) {
        return false;
      }
      if (nextWorkspaceProjectId !== undefined) {
        setWorkspaceActiveProjectId(nextWorkspaceProjectId);
      }
      return true;
    },
    [
      beginRouteAction,
      isCurrentRouteAction,
      setProjectScopedRouteState,
      setWorkspaceActiveProjectId,
    ],
  );

  const selectProject = useCallback(
    async (nextProjectId: string) => {
      await writeProjectRoute({
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          documentIds: null,
          projectId: nextProjectId || null,
          threadId: null,
        },
      });
    },
    [writeProjectRoute],
  );

  const prepareProjectSelectionIntent = useCallback(
    (input: ProjectSelectionIntentInput): ProjectSelectionIntent => {
      if (input.type === "none") {
        return { type: "none" };
      }

      return {
        requestApiUrl: input.requestApiUrl,
        requestScope: {
          apiUrl: visibleRouteRef.current.apiUrl,
          projectId: visibleRouteRef.current.projectId,
        },
        type: input.type,
      };
    },
    [visibleRouteRef],
  );

  const afterProjectSelected = useCallback(
    async (project: ProjectRead, intent: ProjectSelectionIntent) => {
      if (intent.type === "none") {
        return;
      }

      const { requestApiUrl, requestScope } = intent;
      if (requestApiUrl !== requestScope.apiUrl) {
        return;
      }

      const visibleRoute = visibleRouteRef.current;
      if (
        visibleRoute.apiUrl !== requestScope.apiUrl ||
        visibleRoute.projectId !== requestScope.projectId
      ) {
        return;
      }
      await writeProjectRoute({
        canCommitRoute: (currentRouteState) =>
          currentRouteState.apiUrl === requestScope.apiUrl &&
          currentRouteState.projectId === requestScope.projectId,
        canCommitWorkspace: () => {
          const latestVisibleRoute = visibleRouteRef.current;
          return (
            latestVisibleRoute.apiUrl === requestScope.apiUrl &&
            latestVisibleRoute.projectId === requestScope.projectId
          );
        },
        nextWorkspaceProjectId: project.id || null,
        routeState: {
          documentIds: null,
          projectId: project.id || null,
          threadId: null,
        },
      });
    },
    [visibleRouteRef, writeProjectRoute],
  );

  const prepareProjectDeleteFallbackForCurrentWorkspace = useCallback(
    ({ deletedProjectId }: { deletedProjectId: string }) => {
      const requestScope = {
        apiUrl: visibleRouteRef.current.apiUrl,
        projectId: visibleRouteRef.current.projectId,
      };

      return async ({
        fallbackProjectId,
      }: {
        fallbackProjectId: string | null;
      }) => {
        if (requestScope.projectId !== deletedProjectId) {
          return;
        }
        const visibleRoute = visibleRouteRef.current;
        if (
          visibleRoute.apiUrl !== requestScope.apiUrl ||
          visibleRoute.projectId !== deletedProjectId
        ) {
          return;
        }

        const nextProjectId = fallbackProjectId || null;
        const expectedVisibleProjectId = fallbackProjectId || "";
        await writeProjectRoute({
          canCommitRoute: (currentRouteState) =>
            currentRouteState.apiUrl === requestScope.apiUrl &&
            currentRouteState.projectId === deletedProjectId,
          canCommitWorkspace: () => {
            const latestVisibleRoute = visibleRouteRef.current;
            return (
              latestVisibleRoute.apiUrl === requestScope.apiUrl &&
              latestVisibleRoute.projectId === expectedVisibleProjectId
            );
          },
          nextWorkspaceProjectId: nextProjectId,
          routeState: {
            documentIds: null,
            projectId: nextProjectId,
            threadId: null,
          },
        });
      };
    },
    [visibleRouteRef, writeProjectRoute],
  );

  const normalizeActiveProjectRoute = useCallback(
    async ({
      activeProjectId,
      requestedProjectId,
    }: {
      activeProjectId: string;
      requestedProjectId: string;
    }) => {
      await writeProjectRoute({
        canCommitRoute: (currentRouteState) =>
          currentRouteState.apiUrl === apiUrl &&
          currentRouteState.projectId === requestedProjectId,
        nextWorkspaceProjectId: activeProjectId || null,
        routeState: {
          documentIds: null,
          projectId: activeProjectId || null,
          threadId: null,
        },
      });
    },
    [apiUrl, writeProjectRoute],
  );

  const writeProjectThreadRoute = useCallback(
    async (
      nextProjectId: string,
      nextThreadId: string,
      actionSequence?: number,
    ) => {
      await writeProjectRoute({
        actionSequence,
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          projectId: nextProjectId || null,
          threadId: nextThreadId || null,
        },
      });
    },
    [writeProjectRoute],
  );

  const writeProjectForNewThreadRoute = useCallback(
    async (nextProjectId: string, actionSequence?: number) => {
      await writeProjectRoute({
        actionSequence,
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          projectId: nextProjectId || null,
          threadId: null,
        },
      });
    },
    [writeProjectRoute],
  );

  const clearThreadRoute = useCallback(
    async (actionSequence?: number) => {
      await writeProjectRoute({
        actionSequence,
        routeState: {
          threadId: null,
        },
      });
    },
    [writeProjectRoute],
  );

  const repairSelectedThreadProject = useCallback(
    async ({
      projectId,
      threadId,
    }: {
      projectId: string;
      threadId: string;
    }) => {
      const transactionId = beginTransaction();
      const actionSequence = routeActionSequenceRef.current;
      setDetailState({
        projectId,
        content: "thread-history",
        highlightedTab: "chats",
      });
      setSidebarView("project-detail");
      await writeProjectRoute({
        actionSequence,
        nextWorkspaceProjectId: projectId || null,
        routeState: {
          documentIds: null,
          projectId: projectId || null,
          threadId: threadId || null,
        },
      }).catch((error) => {
        if (isCurrentTransaction(transactionId)) {
          logApiError("Failed to repair selected thread project", error);
        }
      });
    },
    [beginTransaction, isCurrentTransaction, writeProjectRoute],
  );

  const selectThreadRouteById = useCallback(
    async (
      nextThreadId: string,
      actionSequence: number,
    ): Promise<ThreadRouteSelection | null> => {
      const resolvedThreadId = nextThreadId || null;
      if (!resolvedThreadId) {
        await clearThreadRoute(actionSequence);
        return null;
      }
      const projectId = await resolveThreadProjectId(resolvedThreadId);
      if (!projectId) {
        return null;
      }
      const committed = await writeProjectRoute({
        actionSequence,
        nextWorkspaceProjectId: projectId || null,
        routeState: {
          projectId: projectId || null,
          threadId: resolvedThreadId,
        },
      });
      return committed ? { projectId, threadId: resolvedThreadId } : null;
    },
    [clearThreadRoute, resolveThreadProjectId, writeProjectRoute],
  );

  const showProjectThreadHistory = useCallback(
    (projectId: string) => {
      beginTransaction();
      setDetailState({
        projectId,
        content: "thread-history",
        highlightedTab: "chats",
      });
      setSidebarView("project-detail");
    },
    [beginTransaction],
  );

  const openProjectDocuments = useCallback(
    (projectId: string) => {
      beginTransaction();
      setDetailState({
        projectId,
        content: "documents",
        highlightedTab: "documents",
      });
      setSidebarView("project-detail");
    },
    [beginTransaction],
  );

  const selectProjectThread = useCallback(
    async (projectId: string, nextThreadId: string) => {
      const transactionId = beginTransaction();
      const actionSequence = routeActionSequenceRef.current;
      setDetailState({
        projectId,
        content: "thread-history",
        highlightedTab: "chats",
      });
      setSidebarView("project-detail");
      await writeProjectThreadRoute(
        projectId,
        nextThreadId,
        actionSequence,
      ).catch((error) => {
        if (isCurrentTransaction(transactionId)) {
          logApiError("Failed to select project thread", error);
        }
      });
    },
    [beginTransaction, isCurrentTransaction, writeProjectThreadRoute],
  );
  const selectProjectThreadRef = useLatestRef(selectProjectThread);
  const onChatThreadNavigationRef = useLatestRef(onChatThreadNavigation);
  const requestThreadNavigation = useCallback(
    (sourceScope: ChatRunScope & { threadId: null }, nextThreadId: string) => {
      const commit = () =>
        selectProjectThreadRef.current(sourceScope.projectId, nextThreadId);
      const interceptNavigation = onChatThreadNavigationRef.current;
      void (interceptNavigation
        ? interceptNavigation(nextThreadId, commit)
        : commit());
    },
    [onChatThreadNavigationRef, selectProjectThreadRef],
  );
  const chatActionControllerContext = useCreateWorkspaceChatActionController({
    initialScope: {
      apiUrl,
      projectId: activeProjectId || requestedProjectId,
      threadId: threadId ?? null,
    },
    requestThreadNavigation,
  });
  const { controller: chatActionController } = chatActionControllerContext;

  const startNewThreadInProject = useCallback(
    async (projectId: string) => {
      const transactionId = beginTransaction();
      const actionSequence = routeActionSequenceRef.current;
      chatActionController.resetForNewChat();
      setDetailState({
        projectId,
        content: "thread-history",
        highlightedTab: null,
      });
      setSidebarView("project-detail");
      await writeProjectForNewThreadRoute(projectId, actionSequence).catch(
        (error) => {
          if (isCurrentTransaction(transactionId)) {
            logApiError("Failed to start project thread", error);
          }
        },
      );
    },
    [
      beginTransaction,
      chatActionController,
      isCurrentTransaction,
      writeProjectForNewThreadRoute,
    ],
  );

  const selectThreadById = useCallback(
    (nextThreadId: string) => {
      const navigationTransactionId = beginTransaction();
      const actionSequence = routeActionSequenceRef.current;
      void selectThreadRouteById(nextThreadId, actionSequence)
        .then((selection) => {
          if (!selection || !isCurrentTransaction(navigationTransactionId)) {
            return;
          }
          setDetailState({
            projectId: selection.projectId,
            content: "thread-history",
            highlightedTab: "chats",
          });
          setSidebarView("project-detail");
        })
        .catch((error) => {
          if (isCurrentTransaction(navigationTransactionId)) {
            logApiError("Failed to select thread", error);
          }
        });
    },
    [beginTransaction, isCurrentTransaction, selectThreadRouteById],
  );

  const startNewChatFromHeader = useCallback(() => {
    const transactionId = beginTransaction();
    const actionSequence = routeActionSequenceRef.current;
    const projectId = activeProjectId || requestedProjectId;
    chatActionController.resetForNewChat();
    if (!projectId) {
      void clearThreadRoute(actionSequence).catch((error) => {
        if (isCurrentTransaction(transactionId)) {
          logApiError("Failed to start new chat", error);
        }
      });
      return;
    }
    setDetailState((currentDetailState) =>
      currentDetailState?.projectId === projectId
        ? {
            projectId,
            content: "thread-history",
            highlightedTab: null,
          }
        : currentDetailState,
    );
    void writeProjectForNewThreadRoute(projectId, actionSequence).catch(
      (error) => {
        if (isCurrentTransaction(transactionId)) {
          logApiError("Failed to start new chat", error);
        }
      },
    );
  }, [
    activeProjectId,
    beginTransaction,
    chatActionController,
    clearThreadRoute,
    isCurrentTransaction,
    requestedProjectId,
    writeProjectForNewThreadRoute,
  ]);

  const clearThreadForCurrentProject = useCallback(async () => {
    const transactionId = beginTransaction();
    const actionSequence = routeActionSequenceRef.current;
    await clearThreadRoute(actionSequence).catch((error) => {
      if (isCurrentTransaction(transactionId)) {
        logApiError("Failed to clear selected thread", error);
      }
    });
  }, [beginTransaction, clearThreadRoute, isCurrentTransaction]);

  const clearThreadForDeletedThread = useCallback(
    async ({
      projectId,
      threadId: deletedThreadId,
    }: {
      projectId: string;
      threadId: string;
    }) => {
      const requestScope = {
        apiUrl: visibleRouteRef.current.apiUrl,
        projectId: visibleRouteRef.current.projectId,
        threadId: visibleRouteRef.current.threadId,
      };
      if (
        requestScope.projectId !== projectId ||
        requestScope.threadId !== deletedThreadId
      ) {
        return;
      }
      const transactionId = beginTransaction();
      const actionSequence = routeActionSequenceRef.current;
      await writeProjectRoute({
        actionSequence,
        canCommitRoute: (currentRouteState) =>
          currentRouteState.apiUrl === requestScope.apiUrl &&
          currentRouteState.projectId === projectId &&
          currentRouteState.threadId === deletedThreadId,
        routeState: {
          threadId: null,
        },
      }).catch((error) => {
        if (isCurrentTransaction(transactionId)) {
          logApiError("Failed to clear deleted thread", error);
        }
      });
    },
    [
      beginTransaction,
      isCurrentTransaction,
      visibleRouteRef,
      writeProjectRoute,
    ],
  );

  const setSelectedDocumentIds = useCallback(
    async ({
      documentIds,
      visibleScope,
    }: {
      documentIds: string[];
      visibleScope: VisibleWorkspaceScope;
    }) => {
      const visibleRoute = visibleRouteRef.current;
      if (
        visibleRoute.apiUrl !== visibleScope.apiUrl ||
        visibleRoute.projectId !== visibleScope.projectId ||
        visibleRoute.threadId !== visibleScope.threadId
      ) {
        return;
      }

      const actionSequence = routeActionSequenceRef.current;
      await writeProjectRoute({
        actionSequence,
        canCommitRoute: (currentRouteState) =>
          currentRouteState.apiUrl === visibleScope.apiUrl &&
          currentRouteState.projectId === visibleScope.projectId &&
          (currentRouteState.threadId ?? null) === visibleScope.threadId,
        routeState: {
          documentIds,
        },
      }).catch((error) => {
        if (isCurrentRouteAction(actionSequence)) {
          logApiError("Failed to sync selected documents", error);
        }
      });
    },
    [isCurrentRouteAction, visibleRouteRef, writeProjectRoute],
  );

  const returnToProjectList = useCallback(() => {
    beginTransaction();
    setSidebarView("projects");
  }, [beginTransaction]);

  useEffect(() => {
    if (projectsQuery.data === undefined) {
      return;
    }
    const validProjectIds = projects.map((project) => project.id);
    pruneWorkspaceProjects(validProjectIds);
    setWorkspaceActiveProjectId(activeProjectId || null);
  }, [
    activeProjectId,
    projects,
    projectsQuery.data,
    pruneWorkspaceProjects,
    setWorkspaceActiveProjectId,
  ]);

  useEffect(() => {
    if (
      projectsQuery.data === undefined ||
      requestedProjectId === activeProjectId
    ) {
      return;
    }
    void normalizeActiveProjectRoute({ activeProjectId, requestedProjectId });
  }, [
    activeProjectId,
    normalizeActiveProjectRoute,
    projectsQuery.data,
    requestedProjectId,
  ]);

  useEffect(() => {
    if (!threadId || !selectedThreadAuthoritative) {
      return;
    }

    if (isApiErrorCode(selectedThreadError, "chat_thread_not_found")) {
      void clearThreadForCurrentProject();
      return;
    }

    if (!selectedThread || selectedThread.project_id === activeProjectId) {
      return;
    }

    void repairSelectedThreadProject({
      projectId: selectedThread.project_id,
      threadId: selectedThread.id,
    });
  }, [
    activeProjectId,
    clearThreadForCurrentProject,
    repairSelectedThreadProject,
    selectedThread,
    selectedThreadAuthoritative,
    selectedThreadError,
    threadId,
  ]);

  const value = useMemo<WorkspaceNavigationContextValue>(
    () => ({
      afterProjectSelected,
      clearThreadForCurrentProject,
      clearThreadForDeletedThread,
      detailState,
      normalizeActiveProjectRoute,
      openProjectDocuments,
      prepareProjectDeleteFallbackForCurrentWorkspace,
      prepareProjectSelectionIntent,
      returnToProjectList,
      selectProject,
      selectProjectThread,
      selectThreadById,
      setSelectedDocumentIds,
      showProjectThreadHistory,
      sidebarView,
      startNewChatFromHeader,
      startNewThreadInProject,
    }),
    [
      afterProjectSelected,
      clearThreadForCurrentProject,
      clearThreadForDeletedThread,
      detailState,
      normalizeActiveProjectRoute,
      openProjectDocuments,
      prepareProjectDeleteFallbackForCurrentWorkspace,
      prepareProjectSelectionIntent,
      returnToProjectList,
      selectProject,
      selectProjectThread,
      selectThreadById,
      setSelectedDocumentIds,
      showProjectThreadHistory,
      sidebarView,
      startNewChatFromHeader,
      startNewThreadInProject,
    ],
  );

  return (
    <ChatActionControllerProvider value={chatActionControllerContext}>
      <WorkspaceNavigationContext.Provider value={value}>
        {children}
      </WorkspaceNavigationContext.Provider>
    </ChatActionControllerProvider>
  );
}

export function useWorkspaceNavigation() {
  const context = use(WorkspaceNavigationContext);
  if (!context) {
    throw new Error(
      "useWorkspaceNavigation must be used within a WorkspaceNavigationProvider",
    );
  }
  return context;
}
