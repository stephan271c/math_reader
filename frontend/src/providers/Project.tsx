"use client";

import { useCallback, useEffect, useMemo, useRef } from "react";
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
  setProjectScopedRouteState: ReturnType<
    typeof useWorkspaceRouteState
  >["setProjectScopedRouteState"];
}

export interface ProjectWorkspace {
  apiUrl: string;
  assistantId: string;
  projectId: string;
  projectScope: ProjectScopeSnapshot;
  getCurrentProjectScope: () => ProjectScopeSnapshot;
  setProjectId: (projectId: string) => void;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  projects: ProjectRead[];
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  loading: boolean;
  activateProject: (project: ProjectRead) => void;
  createProject: (name: string) => Promise<ProjectRead>;
  createProjectWithoutActivation: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
}

export interface ProjectScopeSnapshot {
  apiUrl: string;
  projectId: string;
  selectionVersion: number;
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
  const latestApiUrlRef = useRef(apiUrl);
  latestApiUrlRef.current = apiUrl;
  const projectScopeRef = useRef<ProjectScopeSnapshot>({
    apiUrl,
    projectId: activeProjectId,
    selectionVersion: 0,
  });
  if (
    projectScopeRef.current.apiUrl !== apiUrl ||
    projectScopeRef.current.projectId !== activeProjectId
  ) {
    projectScopeRef.current = {
      apiUrl,
      projectId: activeProjectId,
      selectionVersion: projectScopeRef.current.selectionVersion + 1,
    };
  }
  const latestVisibleProjectScopeRef = useRef({
    apiUrl,
    projectId: activeProjectId,
  });
  latestVisibleProjectScopeRef.current = {
    apiUrl,
    projectId: activeProjectId,
  };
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

  const getCurrentProjectScope = useCallback(
    () => projectScopeRef.current,
    [],
  );

  const selectProject = useCallback(
    (nextProjectId: string) => {
      projectScopeRef.current = {
        apiUrl: latestApiUrlRef.current,
        projectId: nextProjectId || "",
        selectionVersion: projectScopeRef.current.selectionVersion + 1,
      };
      void setProjectScopedRouteState({
        documentIds: null,
        projectId: nextProjectId || null,
        threadId: null,
      });
      setWorkspaceActiveProjectId(nextProjectId || null);
    },
    [setProjectScopedRouteState, setWorkspaceActiveProjectId],
  );

  const createProjectMutation = useMutation({
    mutationFn: ({ apiUrl, name }: { apiUrl: string; name: string }) =>
      createProjectRequest(apiUrl, name),
  });
  const renameProjectMutation = useMutation({
    mutationFn: ({
      apiUrl,
      name,
      projectId,
    }: {
      apiUrl: string;
      name: string;
      projectId: string;
    }) => updateProjectName(apiUrl, projectId, name),
  });
  const deleteProjectMutation = useMutation({
    mutationFn: ({
      apiUrl,
      projectId,
    }: {
      apiUrl: string;
      projectId: string;
    }) => deleteProjectRequest(apiUrl, projectId),
  });

  const setProjectId = useCallback(
    (nextProjectId: string) => {
      selectProject(nextProjectId);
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
      selectProject(project.id);
    },
    [apiUrl, queryClient, selectProject],
  );

  const createProjectWithoutActivation = useCallback(
    async (name: string): Promise<ProjectRead> => {
      const trimmedName = name.trim();
      if (!trimmedName) {
        throw new Error("Project name is required.");
      }
      const requestApiUrl = apiUrl;
      const project = await createProjectMutation.mutateAsync({
        apiUrl: requestApiUrl,
        name: trimmedName,
      });
      queryClient.setQueryData<ProjectRead[]>(
        queryKeys.projects(requestApiUrl),
        (currentProjects) => upsertProjectAtTop(currentProjects, project),
      );
      return project;
    },
    [apiUrl, createProjectMutation, queryClient],
  );

  const createProject = useCallback(
    async (name: string): Promise<ProjectRead> => {
      const requestApiUrl = apiUrl;
      const project = await createProjectWithoutActivation(name);
      if (latestApiUrlRef.current === requestApiUrl) {
        selectProject(project.id);
      }
      return project;
    },
    [apiUrl, createProjectWithoutActivation, selectProject],
  );

  const renameProject = useCallback(
    async (targetProjectId: string, name: string): Promise<ProjectRead> => {
      const trimmedName = name.trim();
      if (!trimmedName) {
        throw new Error("Project name is required.");
      }
      const requestApiUrl = apiUrl;
      const project = await renameProjectMutation.mutateAsync({
        apiUrl: requestApiUrl,
        name: trimmedName,
        projectId: targetProjectId,
      });
      const projectsKey = queryKeys.projects(requestApiUrl);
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
      const requestApiUrl = apiUrl;
      const requestActiveProjectId = activeProjectId;
      const projectsKey = queryKeys.projects(requestApiUrl);
      const previousProjects =
        queryClient.getQueryData<ProjectRead[]>(projectsKey) ?? projects;
      await deleteProjectMutation.mutateAsync({
        apiUrl: requestApiUrl,
        projectId: targetProjectId,
      });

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
        queryKey: queryKeys.projectDocuments(requestApiUrl, targetProjectId),
      });
      queryClient.removeQueries({
        exact: true,
        queryKey: queryKeys.projectThreads(requestApiUrl, targetProjectId),
      });

      const latestVisibleProjectScope = latestVisibleProjectScopeRef.current;
      if (latestVisibleProjectScope.apiUrl !== requestApiUrl) {
        return;
      }

      removeProjectWorkspace(targetProjectId);

      if (
        targetProjectId === requestActiveProjectId &&
        latestVisibleProjectScope.projectId === targetProjectId
      ) {
        const fallbackProjectId = remainingProjects?.[0]?.id ?? "";
        selectProject(fallbackProjectId);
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

  const isCreatingProject =
    createProjectMutation.isPending &&
    createProjectMutation.variables?.apiUrl === apiUrl;
  const isDeletingProject =
    deleteProjectMutation.isPending &&
    deleteProjectMutation.variables?.apiUrl === apiUrl;
  const isRenamingProject =
    renameProjectMutation.isPending &&
    renameProjectMutation.variables?.apiUrl === apiUrl;

  return useMemo<ProjectWorkspace>(
    () => ({
      apiUrl,
      assistantId,
      projectId: activeProjectId,
      projectScope: projectScopeRef.current,
      getCurrentProjectScope,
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
      createProjectWithoutActivation,
      deleteProject,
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
      createProject,
      createProjectWithoutActivation,
      deleteProject,
      documentIds,
      getCurrentProjectScope,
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
