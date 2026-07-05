"use client";

import {
  createContext,
  use,
  useCallback,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useProjectRouteActions } from "@/hooks/use-project-route-actions";
import { getChatThreadForApi } from "@/lib/chat-api";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { findCachedChatThread } from "@/lib/thread-list-cache";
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
  detailState: SelectedProjectDetailState | null;
  openProjectDocuments: (projectId: string) => void;
  selectProjectThread: (projectId: string, threadId: string) => void;
  selectThreadById: (threadId: string) => void;
  showProjectThreadHistory: (projectId: string) => void;
  sidebarView: NavigationSidebarView;
  startNewChatFromHeader: () => void;
  startNewThreadInProject: (projectId: string) => void;
  returnToProjectList: () => void;
};

const WorkspaceNavigationContext = createContext<
  WorkspaceNavigationContextValue | undefined
>(undefined);

export function WorkspaceNavigationProvider({
  children,
  resetChatDraft,
}: {
  children?: ReactNode;
  resetChatDraft: (() => void) | null;
}) {
  const queryClient = useQueryClient();
  const { activeProjectId, apiUrl, navigationInputs, requestedProjectId } =
    useWorkspaceScope();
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
  const routeActions = useProjectRouteActions({
    apiUrl,
    resolveThreadProjectId,
    visibleProjectId: activeProjectId || requestedProjectId,
    setProjectScopedRouteState: navigationInputs.setProjectScopedRouteState,
  });
  const [sidebarView, setSidebarView] =
    useState<NavigationSidebarView>("projects");
  const [detailState, setDetailState] =
    useState<SelectedProjectDetailState | null>(null);
  const transactionIdRef = useRef(0);

  const beginTransaction = useCallback(() => {
    routeActions.cancelPendingRouteAction();
    transactionIdRef.current += 1;
    return transactionIdRef.current;
  }, [routeActions]);

  const isCurrentTransaction = useCallback(
    (candidateTransactionId: number) =>
      transactionIdRef.current === candidateTransactionId,
    [],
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
    (projectId: string, nextThreadId: string) => {
      const transactionId = beginTransaction();
      setDetailState({
        projectId,
        content: "thread-history",
        highlightedTab: "chats",
      });
      setSidebarView("project-detail");
      void routeActions
        .selectProjectThread(projectId, nextThreadId)
        .catch((error) => {
          if (isCurrentTransaction(transactionId)) {
            logApiError("Failed to select project thread", error);
          }
        });
    },
    [beginTransaction, isCurrentTransaction, routeActions],
  );

  const startNewThreadInProject = useCallback(
    (projectId: string) => {
      const transactionId = beginTransaction();
      resetChatDraft?.();
      setDetailState({
        projectId,
        content: "thread-history",
        highlightedTab: null,
      });
      setSidebarView("project-detail");
      void routeActions.selectProjectForNewThread(projectId).catch((error) => {
        if (isCurrentTransaction(transactionId)) {
          logApiError("Failed to start project thread", error);
        }
      });
    },
    [beginTransaction, isCurrentTransaction, resetChatDraft, routeActions],
  );

  const selectThreadById = useCallback(
    (nextThreadId: string) => {
      const navigationTransactionId = beginTransaction();
      void routeActions
        .selectThreadById(nextThreadId)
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
    [beginTransaction, isCurrentTransaction, routeActions],
  );

  const startNewChatFromHeader = useCallback(() => {
    const transactionId = beginTransaction();
    const projectId = activeProjectId || requestedProjectId;
    resetChatDraft?.();
    if (!projectId) {
      void routeActions.clearThreadForCurrentProject().catch((error) => {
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
    void routeActions.selectProjectForNewThread(projectId).catch((error) => {
      if (isCurrentTransaction(transactionId)) {
        logApiError("Failed to start new chat", error);
      }
    });
  }, [
    activeProjectId,
    beginTransaction,
    isCurrentTransaction,
    requestedProjectId,
    resetChatDraft,
    routeActions,
  ]);

  const returnToProjectList = useCallback(() => {
    beginTransaction();
    setSidebarView("projects");
  }, [beginTransaction]);

  const value = useMemo<WorkspaceNavigationContextValue>(
    () => ({
      detailState,
      openProjectDocuments,
      returnToProjectList,
      selectProjectThread,
      selectThreadById,
      showProjectThreadHistory,
      sidebarView,
      startNewChatFromHeader,
      startNewThreadInProject,
    }),
    [
      detailState,
      openProjectDocuments,
      returnToProjectList,
      selectProjectThread,
      selectThreadById,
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
