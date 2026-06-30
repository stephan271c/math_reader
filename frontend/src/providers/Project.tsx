"use client";

import { useCallback, useEffect, useMemo } from "react";

import { type DocumentRead, type ProjectRead } from "@/lib/backend-api";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  useProjectActions,
  type EnsureProjectByNameOptions,
} from "@/hooks/use-project-actions";
import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
export { useSelection } from "./selection";
export { useActiveProject };
export type { ActiveProjectIdentity } from "@/hooks/use-active-project";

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
  ) => Promise<ProjectRead>;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
}

export function useProjectWorkspaceSync() {
  const {
    activeProjectId,
    projects,
    projectsQuery,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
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
    apiUrl,
    assistantId,
    documentIds,
    setDocumentIds,
  } = useWorkspaceRouteState();
  const {
    activeProjectId,
    loading,
    projects,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();

  const projectDocumentsQuery = useProjectDocuments(apiUrl, activeProjectId);
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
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
    projectId: requestedProjectId,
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
      loading,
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
      loading,
      projectDocuments,
      projectDocumentsLoaded,
      projects,
      refreshProjectDocuments,
      renameProject,
      setProjectId,
      setSelectedDocumentIds,
    ],
  );
}
