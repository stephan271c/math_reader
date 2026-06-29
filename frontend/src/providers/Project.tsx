"use client";

import { useCallback, useEffect, useMemo } from "react";

import { type DocumentRead, type ProjectRead } from "@/lib/backend-api";
import { resolveActiveProjectId } from "@/lib/projects";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  useProjectActions,
  type EnsureProjectByNameOptions,
} from "@/hooks/use-project-actions";
import { useProjects, useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
export { useSelection } from "./selection";

interface ProjectWorkspaceState {
  apiUrl: string;
  assistantId: string;
  documentIds: string[];
  activeProjectId: string;
  hasProjectIdQuery: boolean;
  projects: ProjectRead[];
  projectsQuery: ReturnType<typeof useProjects>;
  requestedProjectId: string;
  setDocumentIds: ReturnType<typeof useWorkspaceRouteState>["setDocumentIds"];
  setProjectScopedRouteState: ReturnType<
    typeof useWorkspaceRouteState
  >["setProjectScopedRouteState"];
}

export interface ProjectWorkspace {
  apiUrl: string;
  assistantId: string;
  projectId: string;
  setProjectId: (projectId: string) => Promise<void>;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  projects: ProjectRead[];
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  loading: boolean;
  activateProject: (project: ProjectRead) => Promise<void>;
  createAndSelectProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  ensureProjectByName: (
    name: string,
    options?: EnsureProjectByNameOptions,
  ) => Promise<ProjectRead | null>;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
}

function useProjectWorkspaceState(): ProjectWorkspaceState {
  const {
    apiUrl,
    assistantId,
    projectId: requestedProjectId,
    documentIds,
    hasProjectIdQuery,
    setDocumentIds,
    setProjectScopedRouteState,
  } = useWorkspaceRouteState();
  const persistedProjectId = useWorkspaceStateStore(
    (state) => state.activeProjectId,
  );
  const projectsQuery = useProjects(apiUrl);
  const projects = projectsQuery.data ?? [];
  const activeProjectId = useMemo(
    () =>
      resolveActiveProjectId({
        hasProjectIdQuery,
        persistedProjectId,
        projects,
        requestedProjectId,
      }),
    [hasProjectIdQuery, persistedProjectId, projects, requestedProjectId],
  );

  return {
    apiUrl,
    assistantId,
    documentIds,
    activeProjectId,
    hasProjectIdQuery,
    projects,
    projectsQuery,
    requestedProjectId,
    setDocumentIds,
    setProjectScopedRouteState,
  };
}

export function useProjectWorkspaceSync() {
  const {
    activeProjectId,
    projects,
    projectsQuery,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useProjectWorkspaceState();
  const pruneWorkspaceProjects = useWorkspaceStateStore(
    (state) => state.pruneProjects,
  );
  const setWorkspaceActiveProjectId = useWorkspaceStateStore(
    (state) => state.setActiveProjectId,
  );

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
    void setProjectScopedRouteState({
      documentIds: null,
      projectId: activeProjectId || null,
      threadId: null,
    });
  }, [
    activeProjectId,
    projectsQuery.data,
    requestedProjectId,
    setProjectScopedRouteState,
  ]);
}

export function useProject(): ProjectWorkspace {
  const {
    activeProjectId,
    apiUrl,
    assistantId,
    documentIds,
    projects,
    projectsQuery,
    setDocumentIds,
    setProjectScopedRouteState,
  } = useProjectWorkspaceState();

  const projectDocumentsQuery = useProjectDocuments(apiUrl, activeProjectId);
  const projectDocuments = projectDocumentsQuery.data ?? [];
  const projectDocumentsLoaded =
    !activeProjectId ||
    projectDocumentsQuery.isSuccess ||
    projectDocumentsQuery.isError;

  const {
    activateProject,
    createProject: createProjectAction,
    deleteProject,
    ensureProjectByName,
    isCreatingProject,
    isDeletingProject,
    isRenamingProject,
    refreshProjectDocuments,
    renameProject,
    selectProject,
  } = useProjectActions({
    activeProjectId,
    apiUrl,
    setProjectScopedRouteState,
  });

  const setProjectId = useCallback(
    (nextProjectId: string) => selectProject(nextProjectId),
    [selectProject],
  );

  const setSelectedDocumentIds = useCallback(
    (nextDocumentIds: string[]) => {
      void setDocumentIds(nextDocumentIds);
    },
    [setDocumentIds],
  );

  const createAndSelectProject = useCallback(
    (name: string): Promise<ProjectRead> =>
      createProjectAction(name, { select: true }),
    [createProjectAction],
  );

  return useMemo<ProjectWorkspace>(
    () => ({
      apiUrl,
      assistantId,
      projectId: activeProjectId,
      setProjectId,
      selectedDocumentIds: documentIds,
      setSelectedDocumentIds,
      projects,
      projectDocuments,
      projectDocumentsLoaded,
      loading:
        projectsQuery.isLoading ||
        (projectsQuery.isFetching && projects.length === 0),
      activateProject,
      createAndSelectProject,
      deleteProject,
      ensureProjectByName,
      isCreatingProject,
      isDeletingProject,
      isRenamingProject,
      renameProject,
      refreshProjectDocuments,
    }),
    [
      activeProjectId,
      activateProject,
      apiUrl,
      assistantId,
      createAndSelectProject,
      deleteProject,
      ensureProjectByName,
      documentIds,
      isCreatingProject,
      isDeletingProject,
      isRenamingProject,
      projectDocuments,
      projectDocumentsLoaded,
      projects,
      projectsQuery.isFetching,
      projectsQuery.isLoading,
      refreshProjectDocuments,
      renameProject,
      setProjectId,
      setSelectedDocumentIds,
    ],
  );
}
