"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import {
  isSelectedThreadQueryAuthoritative,
  useChatThread,
  useProjectDocuments,
} from "@/hooks/use-server-state";
import {
  WorkspaceRouteStateProvider,
  useWorkspaceRouteState,
} from "@/hooks/use-workspace-route-state";
import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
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

export interface WorkspaceScope {
  activeProject: ProjectRead | null;
  activeProjectId: string;
  apiUrl: string;
  documentIds: string[];
  hasDocumentIdsQuery: boolean;
  hasProjectIdQuery: boolean;
  loading: boolean;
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
    activeProject,
    activeProjectId,
    apiUrl,
    hasProjectIdQuery,
    loading,
    projects,
    projectsQuery,
    requestedProjectId,
  } = useActiveProject(routeState);
  const { documentIds, hasDocumentIdsQuery, threadId } = routeState;
  const selectedThreadQuery = useChatThread(apiUrl, threadId ?? "", {
    retry: false,
    staleTime: 0,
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
  const selectedThreadLoaded = selectedThreadWorkspace.loaded;

  const value = useMemo<WorkspaceScope>(
    () => ({
      activeProject,
      activeProjectId,
      apiUrl,
      documentIds,
      hasDocumentIdsQuery,
      hasProjectIdQuery,
      loading,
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
