"use client";

import {
  createContext,
  use,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectRouteActions } from "@/hooks/use-project-route-actions";
import { useChatThread, useProjectDocuments } from "@/hooks/use-server-state";
import {
  useWorkspaceRouteState,
} from "@/hooks/use-workspace-route-state";
import { isApiErrorCode } from "@/lib/api-errors";
import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";

type WorkspaceRouteState = ReturnType<typeof useWorkspaceRouteState>;
type ActiveProjectState = ReturnType<typeof useActiveProject>;

export type WorkspaceScopeThreadWorkspace =
  | {
      loaded: true;
      workspaceState: ChatThreadWorkspaceStateForApi | null;
    }
  | {
      loaded: false;
      workspaceState: null;
    };

type SelectedThreadResolution =
  | { key: string; status: "idle" | "pending" }
  | { key: string; status: "success"; thread: ChatThread | null }
  | { error: unknown; key: string; status: "error" };

export interface WorkspaceScope {
  activeProject: ProjectRead | null;
  activeProjectId: string;
  apiUrl: string;
  documentIds: string[];
  documentRouteInput: Pick<WorkspaceRouteState, "setDocumentIds">;
  hasDocumentIdsQuery: boolean;
  hasProjectIdQuery: boolean;
  loading: boolean;
  navigationInputs: Pick<WorkspaceRouteState, "setProjectScopedRouteState">;
  projectDocuments: DocumentRead[];
  projectDocumentsError: Error | null;
  projectDocumentsLoaded: boolean;
  projectDocumentsReadyForWorkspaceSync: boolean;
  projects: ProjectRead[];
  projectsQuery: ActiveProjectState["projectsQuery"];
  requestedProjectId: string;
  selectedThread: ChatThread | null;
  selectedThreadAuthoritative: boolean;
  selectedThreadError: unknown;
  selectedThreadLoaded: boolean;
  selectedThreadWorkspace: WorkspaceScopeThreadWorkspace;
  threadId: string | null;
}

const WorkspaceScopeContext = createContext<WorkspaceScope | undefined>(
  undefined,
);

function selectedThreadResolutionKey(apiUrl: string, threadId: string | null) {
  return `${apiUrl}\u0000${threadId ?? ""}`;
}

export function WorkspaceScopeProvider({ children }: { children: ReactNode }) {
  const routeState = useWorkspaceRouteState();
  const {
    activeProject,
    activeProjectId,
    apiUrl,
    hasProjectIdQuery,
    loading,
    projects,
    projectsQuery,
    requestedProjectId,
  } = useActiveProject();
  const {
    documentIds,
    hasDocumentIdsQuery,
    setDocumentIds,
    setProjectScopedRouteState,
    threadId,
  } = routeState;
  const selectedThreadRepairRouteActions = useProjectRouteActions({
    apiUrl,
    visibleProjectId: activeProjectId || requestedProjectId,
    setProjectScopedRouteState,
  });
  const selectedThreadQuery = useChatThread(apiUrl, threadId ?? "", {
    enabled: false,
    retry: false,
    staleTime: 0,
  });
  const { refetch: refetchSelectedThread } = selectedThreadQuery;
  const selectedThreadKey = selectedThreadResolutionKey(apiUrl, threadId);
  const [selectedThreadResolution, setSelectedThreadResolution] =
    useState<SelectedThreadResolution>({
      key: selectedThreadKey,
      status: threadId ? "pending" : "idle",
    });
  const projectDocumentsQuery = useProjectDocuments(apiUrl, activeProjectId);
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
  const projectDocumentsLoaded =
    !activeProjectId ||
    projectDocumentsQuery.isSuccess ||
    projectDocumentsQuery.isError;
  const projectDocumentsReadyForWorkspaceSync =
    !activeProjectId || projectDocumentsQuery.isSuccess;
  const selectedThreadAuthoritative =
    !threadId ||
    (selectedThreadResolution.key === selectedThreadKey &&
      selectedThreadResolution.status !== "pending");
  const selectedThreadError =
    Boolean(threadId) &&
    selectedThreadAuthoritative &&
    selectedThreadResolution.status === "error"
      ? selectedThreadResolution.error
      : null;
  const selectedThreadNotFound = isApiErrorCode(
    selectedThreadError,
    "chat_thread_not_found",
  );
  const selectedThreadResolutionSucceeded =
    selectedThreadResolution.key === selectedThreadKey &&
    selectedThreadResolution.status === "success";
  const authoritativeSelectedThread = selectedThreadResolutionSucceeded
    ? selectedThreadResolution.thread
    : null;
  const selectedThread = selectedThreadResolutionSucceeded
    ? authoritativeSelectedThread
    : null;
  const selectedThreadWorkspace = useMemo<WorkspaceScopeThreadWorkspace>(() => {
    if (!threadId) {
      return { loaded: true, workspaceState: null };
    }
    if (
      selectedThreadResolutionSucceeded &&
      authoritativeSelectedThread &&
      authoritativeSelectedThread.project_id === activeProjectId
    ) {
      return {
        loaded: true,
        workspaceState: authoritativeSelectedThread.workspaceState,
      };
    }
    return { loaded: false, workspaceState: null };
  }, [
    activeProjectId,
    authoritativeSelectedThread,
    selectedThreadResolutionSucceeded,
    threadId,
  ]);
  const selectedThreadLoaded = selectedThreadWorkspace.loaded;

  useEffect(() => {
    if (!threadId) {
      return;
    }

    let cancelled = false;

    void refetchSelectedThread({ cancelRefetch: true })
      .then((result) => {
        if (cancelled) {
          return;
        }
        setSelectedThreadResolution(
          result.isError
            ? {
                error: result.error,
                key: selectedThreadKey,
                status: "error",
              }
            : {
                key: selectedThreadKey,
                status: "success",
                thread: result.data ?? null,
              },
        );
      })
      .catch((error: unknown) => {
        if (cancelled) {
          return;
        }
        setSelectedThreadResolution({
          error,
          key: selectedThreadKey,
          status: "error",
        });
      });

    return () => {
      cancelled = true;
    };
  }, [refetchSelectedThread, selectedThreadKey, threadId]);

  useEffect(() => {
    if (!threadId) {
      return;
    }

    if (selectedThreadNotFound) {
      void selectedThreadRepairRouteActions.clearThreadForCurrentProject();
      return;
    }

    if (
      !selectedThreadResolutionSucceeded ||
      !authoritativeSelectedThread ||
      authoritativeSelectedThread.project_id === activeProjectId
    ) {
      return;
    }

    void selectedThreadRepairRouteActions.repairSelectedThreadProject(
      authoritativeSelectedThread.project_id,
      authoritativeSelectedThread.id,
    );
  }, [
    activeProjectId,
    authoritativeSelectedThread,
    selectedThreadNotFound,
    selectedThreadResolutionSucceeded,
    selectedThreadRepairRouteActions,
    threadId,
  ]);

  const value = useMemo<WorkspaceScope>(
    () => ({
      activeProject,
      activeProjectId,
      apiUrl,
      documentIds,
      documentRouteInput: { setDocumentIds },
      hasDocumentIdsQuery,
      hasProjectIdQuery,
      loading,
      navigationInputs: { setProjectScopedRouteState },
      projectDocuments,
      projectDocumentsError: projectDocumentsQuery.error ?? null,
      projectDocumentsLoaded,
      projectDocumentsReadyForWorkspaceSync,
      projects,
      projectsQuery,
      requestedProjectId,
      selectedThread,
      selectedThreadAuthoritative,
      selectedThreadError,
      selectedThreadLoaded,
      selectedThreadWorkspace,
      threadId: threadId ?? null,
    }),
    [
      activeProject,
      activeProjectId,
      apiUrl,
      documentIds,
      hasDocumentIdsQuery,
      hasProjectIdQuery,
      loading,
      projectDocuments,
      projectDocumentsLoaded,
      projectDocumentsReadyForWorkspaceSync,
      projectDocumentsQuery.error,
      projects,
      projectsQuery,
      requestedProjectId,
      selectedThread,
      selectedThreadAuthoritative,
      selectedThreadError,
      selectedThreadLoaded,
      selectedThreadWorkspace,
      setDocumentIds,
      setProjectScopedRouteState,
      threadId,
    ],
  );

  return (
    <WorkspaceScopeContext.Provider value={value}>
      {children}
    </WorkspaceScopeContext.Provider>
  );
}

export function useWorkspaceScope() {
  const context = use(WorkspaceScopeContext);
  if (!context) {
    throw new Error(
      "useWorkspaceScope must be used within a WorkspaceScopeProvider",
    );
  }
  return context;
}
