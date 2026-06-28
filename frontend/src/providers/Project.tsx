"use client";

import { useCallback, useEffect, useMemo } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";

import {
  createProject as createProjectRequest,
  deleteProject as deleteProjectRequest,
  updateProjectName,
  type DocumentRead,
  type ProjectRead,
} from "@/lib/backend-api";
import { queryKeys } from "@/lib/query-keys";
import { resolveActiveProjectId } from "@/lib/projects";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProjects, useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
export { useSelection } from "./selection";

function upsertProjectAtTop(
  projects: ProjectRead[] | undefined,
  project: ProjectRead,
): ProjectRead[] {
  return [
    project,
    ...(projects ?? []).filter((item) => item.id !== project.id),
  ];
}

function replaceProjectInList(
  projects: ProjectRead[] | undefined,
  project: ProjectRead,
): ProjectRead[] | undefined {
  if (!projects) {
    return undefined;
  }
  return projects.map((item) => (item.id === project.id ? project : item));
}

function removeProjectFromList(
  projects: ProjectRead[] | undefined,
  projectId: string,
): ProjectRead[] | undefined {
  if (!projects) {
    return undefined;
  }
  return projects.filter((project) => project.id !== projectId);
}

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
  setProjectId: ReturnType<typeof useWorkspaceRouteState>["setProjectId"];
  setProjectScopedRouteState: ReturnType<
    typeof useWorkspaceRouteState
  >["setProjectScopedRouteState"];
}

export interface ProjectWorkspace {
  apiUrl: string;
  assistantId: string;
  projectId: string;
  setProjectId: (projectId: string) => void;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  projects: ProjectRead[];
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  loading: boolean;
  activateProject: (project: ProjectRead) => void;
  createProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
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
    setProjectId,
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
    setProjectId,
    setProjectScopedRouteState,
  };
}

export function useProjectWorkspaceSync() {
  const {
    activeProjectId,
    projects,
    projectsQuery,
    requestedProjectId,
    setProjectId,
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
    void setProjectId(activeProjectId);
  }, [
    activeProjectId,
    projectsQuery.data,
    requestedProjectId,
    setProjectId,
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
    setProjectId: setRouteProjectId,
    setProjectScopedRouteState,
  } = useProjectWorkspaceState();
  const queryClient = useQueryClient();
  const setWorkspaceActiveProjectId = useWorkspaceStateStore(
    (state) => state.setActiveProjectId,
  );
  const removeProjectWorkspace = useWorkspaceStateStore(
    (state) => state.removeProjectWorkspace,
  );

  const projectDocumentsQuery = useProjectDocuments(apiUrl, activeProjectId);
  const projectDocuments = projectDocumentsQuery.data ?? [];
  const projectDocumentsLoaded =
    !activeProjectId ||
    projectDocumentsQuery.isSuccess ||
    projectDocumentsQuery.isError;

  const writeProjectRoute = useCallback(
    (nextProjectId: string, clearProjectScopedRouteState: boolean) => {
      if (clearProjectScopedRouteState) {
        void setProjectScopedRouteState({
          documentIds: null,
          projectId: nextProjectId || null,
          threadId: null,
        });
        return;
      }
      void setRouteProjectId(nextProjectId);
    },
    [setProjectScopedRouteState, setRouteProjectId],
  );

  const selectProject = useCallback(
    (
      nextProjectId: string,
      options: { clearProjectScopedRouteState: boolean },
    ) => {
      writeProjectRoute(
        nextProjectId,
        options.clearProjectScopedRouteState,
      );
      setWorkspaceActiveProjectId(nextProjectId || null);
    },
    [setWorkspaceActiveProjectId, writeProjectRoute],
  );

  const createProjectMutation = useMutation({
    mutationFn: (name: string) => createProjectRequest(apiUrl, name),
  });
  const renameProjectMutation = useMutation({
    mutationFn: ({
      name,
      projectId,
    }: {
      name: string;
      projectId: string;
    }) => updateProjectName(apiUrl, projectId, name),
  });
  const deleteProjectMutation = useMutation({
    mutationFn: (projectId: string) => deleteProjectRequest(apiUrl, projectId),
  });

  const setProjectId = useCallback(
    (nextProjectId: string) => {
      selectProject(nextProjectId, {
        clearProjectScopedRouteState: true,
      });
    },
    [selectProject],
  );

  const setSelectedDocumentIds = useCallback(
    (nextDocumentIds: string[]) => {
      void setDocumentIds(nextDocumentIds);
    },
    [setDocumentIds],
  );

  const activateProject = useCallback(
    (project: ProjectRead) => {
      queryClient.setQueryData<ProjectRead[]>(
        queryKeys.projects(apiUrl),
        (currentProjects) => upsertProjectAtTop(currentProjects, project),
      );
      selectProject(project.id, {
        clearProjectScopedRouteState: true,
      });
    },
    [apiUrl, queryClient, selectProject],
  );

  const createProject = useCallback(
    async (name: string): Promise<ProjectRead> => {
      const trimmedName = name.trim();
      if (!trimmedName) {
        throw new Error("Project name is required.");
      }
      const project = await createProjectMutation.mutateAsync(trimmedName);
      queryClient.setQueryData<ProjectRead[]>(
        queryKeys.projects(apiUrl),
        (currentProjects) => upsertProjectAtTop(currentProjects, project),
      );
      selectProject(project.id, {
        clearProjectScopedRouteState: true,
      });
      return project;
    },
    [apiUrl, createProjectMutation, queryClient, selectProject],
  );

  const renameProject = useCallback(
    async (targetProjectId: string, name: string): Promise<ProjectRead> => {
      const trimmedName = name.trim();
      if (!trimmedName) {
        throw new Error("Project name is required.");
      }
      const project = await renameProjectMutation.mutateAsync({
        name: trimmedName,
        projectId: targetProjectId,
      });
      const projectsKey = queryKeys.projects(apiUrl);
      queryClient.setQueryData<ProjectRead[]>(projectsKey, (currentProjects) =>
        replaceProjectInList(currentProjects, project),
      );
      if (queryClient.getQueryData(projectsKey) === undefined) {
        void queryClient.invalidateQueries({
          exact: true,
          queryKey: projectsKey,
        });
      }
      return project;
    },
    [apiUrl, queryClient, renameProjectMutation],
  );

  const deleteProject = useCallback(
    async (targetProjectId: string): Promise<void> => {
      const projectsKey = queryKeys.projects(apiUrl);
      const previousProjects =
        queryClient.getQueryData<ProjectRead[]>(projectsKey) ?? projects;
      await deleteProjectMutation.mutateAsync(targetProjectId);

      const remainingProjects = removeProjectFromList(
        previousProjects,
        targetProjectId,
      );
      if (remainingProjects) {
        queryClient.setQueryData<ProjectRead[]>(projectsKey, remainingProjects);
      }
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: projectsKey,
      });
      queryClient.removeQueries({
        exact: true,
        queryKey: queryKeys.projectDocuments(apiUrl, targetProjectId),
      });
      queryClient.removeQueries({
        exact: true,
        queryKey: queryKeys.projectThreads(apiUrl, targetProjectId),
      });
      removeProjectWorkspace(targetProjectId);

      if (targetProjectId === activeProjectId) {
        const fallbackProjectId = remainingProjects?.[0]?.id ?? "";
        selectProject(fallbackProjectId, {
          clearProjectScopedRouteState: true,
        });
      }
    },
    [
      activeProjectId,
      apiUrl,
      deleteProjectMutation,
      projects,
      queryClient,
      removeProjectWorkspace,
      selectProject,
    ],
  );

  const refreshProjectDocuments = useCallback(
    (projectIdOverride?: string) => {
      const targetProjectId = projectIdOverride ?? activeProjectId;
      if (!targetProjectId) return;
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.projectDocuments(apiUrl, targetProjectId),
      });
    },
    [activeProjectId, apiUrl, queryClient],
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
      createProject,
      deleteProject,
      renameProject,
      refreshProjectDocuments,
    }),
    [
      activeProjectId,
      activateProject,
      apiUrl,
      assistantId,
      createProject,
      deleteProject,
      documentIds,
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
