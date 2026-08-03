"use client";

import {
  createContext,
  use,
  useCallback,
  useMemo,
  type ReactNode,
} from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  isSelectedThreadQueryAuthoritative,
  useChatThread,
  useProjectDocuments,
} from "@/hooks/use-server-state";
import {
  WorkspaceRouteStateProvider,
  useWorkspaceRouteState,
} from "@/hooks/use-workspace-route-state";
import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/api/chat";
import type { ChatThread } from "@/lib/chat/types";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";

export type WorkspaceScopeThreadWorkspace =
  | {
      loaded: true;
      workspaceState: ChatThreadWorkspaceStateForApi | null;
    }
  | {
      loaded: false;
      workspaceState: null;
    };

export type WorkspaceProjectDocumentsFailure = Readonly<{
  apiUrl: string;
  error: unknown;
  projectId: string;
  retry: () => boolean;
}>;

export interface WorkspaceScope {
  activeProjectId: string;
  apiUrl: string;
  documentIds: string[];
  hasDocumentIdsQuery: boolean;
  loading: boolean;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectDocumentsFailure: WorkspaceProjectDocumentsFailure | null;
  projectDocumentsReadyForWorkspaceSync: boolean;
  projects: ProjectRead[];
  projectsLoaded: boolean;
  requestedProjectId: string;
  selectedThread: ChatThread | null;
  selectedThreadAuthoritative: boolean;
  selectedThreadError: unknown;
  selectedThreadWorkspace: WorkspaceScopeThreadWorkspace;
  threadId: CanonicalThreadId | null;
}

const WorkspaceScopeContext = createContext<WorkspaceScope | undefined>(
  undefined,
);

export function WorkspaceScopeProvider({ children }: { children: ReactNode }) {
  return (
    <WorkspaceRouteStateProvider>
      <WorkspaceScopeStateProvider>{children}</WorkspaceScopeStateProvider>
    </WorkspaceRouteStateProvider>
  );
}

function WorkspaceScopeStateProvider({ children }: { children: ReactNode }) {
  const routeState = useWorkspaceRouteState();
  const {
    activeProjectId,
    apiUrl,
    loading,
    projects,
    projectsLoaded,
    requestedProjectId,
  } = useActiveProject(routeState);
  const { documentIds, hasDocumentIdsQuery, threadId } = routeState;
  const selectedCanonicalThreadId = threadId
    ? canonicalThreadId(threadId)
    : null;
  const selectedThreadQuery = useChatThread(apiUrl, selectedCanonicalThreadId, {
    retry: false,
    staleTime: 0,
  });
  const projectDocumentsQuery = useProjectDocuments(apiUrl, activeProjectId, {
    pollStatuses: true,
  });
  const { refetch: refetchProjectDocuments } = projectDocumentsQuery;
  const projectDocumentsScopeRef = useLatestRef({
    apiUrl,
    projectId: activeProjectId,
  });
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
  const projectDocumentsReadyForWorkspaceSync =
    !activeProjectId || projectDocumentsQuery.isSuccess;
  const retryProjectDocuments = useCallback(
    (expectedApiUrl: string, expectedProjectId: string) => {
      const currentScope = projectDocumentsScopeRef.current;
      if (
        currentScope.apiUrl !== expectedApiUrl ||
        currentScope.projectId !== expectedProjectId
      ) {
        return false;
      }
      void refetchProjectDocuments();
      return true;
    },
    [projectDocumentsScopeRef, refetchProjectDocuments],
  );
  const projectDocumentsFailure =
    useMemo<WorkspaceProjectDocumentsFailure | null>(
      () =>
        activeProjectId && projectDocumentsQuery.isError
          ? {
              apiUrl,
              error: projectDocumentsQuery.error,
              projectId: activeProjectId,
              retry: () => retryProjectDocuments(apiUrl, activeProjectId),
            }
          : null,
      [
        activeProjectId,
        apiUrl,
        projectDocumentsQuery.error,
        projectDocumentsQuery.isError,
        retryProjectDocuments,
      ],
    );
  const selectedThreadAuthoritative =
    !threadId || isSelectedThreadQueryAuthoritative(selectedThreadQuery);
  const selectedThreadQuerySucceeded =
    Boolean(threadId) &&
    selectedThreadAuthoritative &&
    selectedThreadQuery.isSuccess;
  const selectedThreadError =
    Boolean(threadId) &&
    selectedThreadAuthoritative &&
    selectedThreadQuery.isError
      ? selectedThreadQuery.error
      : null;
  const selectedThread = selectedThreadQuerySucceeded
    ? (selectedThreadQuery.data ?? null)
    : null;
  const selectedThreadWorkspace = useMemo<WorkspaceScopeThreadWorkspace>(() => {
    if (!threadId) {
      return { loaded: true, workspaceState: null };
    }
    if (selectedThread && selectedThread.project_id === activeProjectId) {
      return {
        loaded: true,
        workspaceState: selectedThread.workspaceState,
      };
    }
    return { loaded: false, workspaceState: null };
  }, [activeProjectId, selectedThread, threadId]);
  const value = useMemo<WorkspaceScope>(
    () => ({
      activeProjectId,
      apiUrl,
      documentIds,
      hasDocumentIdsQuery,
      loading,
      projectDocuments,
      projectDocumentsFailure,
      projectDocumentsReadyForWorkspaceSync,
      projects,
      projectsLoaded,
      requestedProjectId,
      selectedThread,
      selectedThreadAuthoritative,
      selectedThreadError,
      selectedThreadWorkspace,
      threadId: selectedCanonicalThreadId,
    }),
    [
      activeProjectId,
      apiUrl,
      documentIds,
      hasDocumentIdsQuery,
      loading,
      projectDocuments,
      projectDocumentsFailure,
      projectDocumentsReadyForWorkspaceSync,
      projects,
      projectsLoaded,
      requestedProjectId,
      selectedThread,
      selectedThreadAuthoritative,
      selectedThreadError,
      selectedThreadWorkspace,
      selectedCanonicalThreadId,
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
