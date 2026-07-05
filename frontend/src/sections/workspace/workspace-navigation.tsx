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
import { getChatThreadForApi } from "@/lib/chat-api";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { findCachedChatThread } from "@/lib/thread-list-cache";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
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
  applyProjectDeleteRouteFallback: (input: {
    deletedProjectId: string;
    fallbackProjectId: string | null;
    requestApiUrl: string;
    visibleProjectIdAtRequest: string;
  }) => Promise<void>;
  clearThreadForCurrentProject: () => Promise<void>;
  clearThreadForDeletedThread: (input: {
    apiUrl: string;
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
  selectProjectForVisibleScope: (
    projectId: string,
    requestScope: VisibleProjectScope,
  ) => Promise<void>;
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
  selectThreadById: (threadId: string) => void;
  setResetChatDraftCommand: (command: (() => void) | null) => void;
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

const WorkspaceNavigationContext = createContext<
  WorkspaceNavigationContextValue | undefined
>(undefined);

const NO_ROUTE_CHANGE: ProjectScopedRouteState = {};

export function WorkspaceNavigationProvider({
  children,
  resetChatDraft,
}: {
  children?: ReactNode;
  resetChatDraft: (() => void) | null;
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
  const [resetChatDraftCommand, setResetChatDraftCommandState] = useState<
    (() => void) | null
  >(() => resetChatDraft);
  const resetChatDraftRef = useLatestRef(resetChatDraftCommand);
  const transactionIdRef = useRef(0);
  const routeActionSequenceRef = useRef(0);

  useEffect(() => {
    setResetChatDraftCommandState(() => resetChatDraft);
  }, [resetChatDraft]);

  const setResetChatDraftCommand = useCallback(
    (command: (() => void) | null) => {
      setResetChatDraftCommandState(() => command);
    },
    [],
  );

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

  const selectProjectForVisibleScope = useCallback(
    async (
      nextProjectId: string,
      requestScope: VisibleProjectScope,
    ): Promise<void> => {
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
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          documentIds: null,
          projectId: nextProjectId || null,
          threadId: null,
        },
      });
    },
    [visibleRouteRef, writeProjectRoute],
  );

  const applyProjectDeleteRouteFallback = useCallback(
    async ({
      deletedProjectId,
      fallbackProjectId,
      requestApiUrl,
      visibleProjectIdAtRequest,
    }: {
      deletedProjectId: string;
      fallbackProjectId: string | null;
      requestApiUrl: string;
      visibleProjectIdAtRequest: string;
    }) => {
      const requestScope = {
        apiUrl: requestApiUrl,
        projectId: visibleProjectIdAtRequest,
      };
      const visibleRoute = visibleRouteRef.current;
      if (visibleRoute.apiUrl !== requestScope.apiUrl) {
        return;
      }
      if (requestScope.projectId) {
        if (visibleRoute.projectId !== deletedProjectId) {
          return;
        }
      } else if (visibleRoute.projectId) {
        return;
      }

      const nextProjectId = fallbackProjectId || null;
      const expectedVisibleProjectId = fallbackProjectId || "";
      await writeProjectRoute({
        canCommitRoute: (currentRouteState) => {
          if (currentRouteState.apiUrl !== requestScope.apiUrl) {
            return false;
          }
          if (requestScope.projectId) {
            return currentRouteState.projectId === deletedProjectId;
          }
          return !currentRouteState.projectId;
        },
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

  const startNewThreadInProject = useCallback(
    async (projectId: string) => {
      const transactionId = beginTransaction();
      const actionSequence = routeActionSequenceRef.current;
      resetChatDraftRef.current?.();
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
      isCurrentTransaction,
      resetChatDraftRef,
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
    resetChatDraftRef.current?.();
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
    clearThreadRoute,
    isCurrentTransaction,
    requestedProjectId,
    resetChatDraftRef,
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
      apiUrl: requestApiUrl,
      projectId,
      threadId: deletedThreadId,
    }: {
      apiUrl: string;
      projectId: string;
      threadId: string;
    }) => {
      const transactionId = beginTransaction();
      const actionSequence = routeActionSequenceRef.current;
      await writeProjectRoute({
        actionSequence,
        canCommitRoute: (currentRouteState) =>
          currentRouteState.apiUrl === requestApiUrl &&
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
    [beginTransaction, isCurrentTransaction, writeProjectRoute],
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
      applyProjectDeleteRouteFallback,
      clearThreadForCurrentProject,
      clearThreadForDeletedThread,
      detailState,
      normalizeActiveProjectRoute,
      openProjectDocuments,
      returnToProjectList,
      selectProject,
      selectProjectForVisibleScope,
      selectProjectThread,
      selectThreadById,
      setResetChatDraftCommand,
      setSelectedDocumentIds,
      showProjectThreadHistory,
      sidebarView,
      startNewChatFromHeader,
      startNewThreadInProject,
    }),
    [
      applyProjectDeleteRouteFallback,
      clearThreadForCurrentProject,
      clearThreadForDeletedThread,
      detailState,
      normalizeActiveProjectRoute,
      openProjectDocuments,
      returnToProjectList,
      selectProject,
      selectProjectForVisibleScope,
      selectProjectThread,
      selectThreadById,
      setResetChatDraftCommand,
      setSelectedDocumentIds,
      showProjectThreadHistory,
      sidebarView,
      startNewChatFromHeader,
      startNewThreadInProject,
    ],
  );

  return (
    <WorkspaceNavigationContext.Provider value={value}>
      {children}
    </WorkspaceNavigationContext.Provider>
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
