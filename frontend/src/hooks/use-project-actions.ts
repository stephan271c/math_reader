"use client";

import { useCallback, useMemo } from "react";

import type { ProjectRead } from "@/lib/backend-api";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProjectMutations } from "@/hooks/use-project-mutations";
import { useProjectRouteActions } from "@/hooks/use-project-route-actions";
import type { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";

type SetProjectScopedRouteState = ReturnType<
  typeof useWorkspaceRouteState
>["setProjectScopedRouteState"];

interface UseProjectActionsOptions {
  activeProjectId: string;
  apiUrl: string;
  projectId: string;
  setProjectScopedRouteState: SetProjectScopedRouteState;
}

interface ProjectActionOptions {
  apiUrl?: string;
}

interface CreateProjectOptions extends ProjectActionOptions {
  select?: boolean;
}

export interface EnsureProjectByNameOptions extends ProjectActionOptions {
  select?: boolean;
}

export interface ProjectActions {
  activateProject: (
    project: ProjectRead,
    options?: ProjectActionOptions,
  ) => Promise<void>;
  createProject: (
    name: string,
    options?: CreateProjectOptions,
  ) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  ensureProjectByName: (
    name: string,
    options?: EnsureProjectByNameOptions,
  ) => Promise<ProjectRead>;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  selectProject: (projectId: string) => Promise<void>;
}

export function useProjectActions({
  activeProjectId,
  apiUrl,
  projectId,
  setProjectScopedRouteState,
}: UseProjectActionsOptions): ProjectActions {
  const mutations = useProjectMutations({
    activeProjectId,
    apiUrl,
  });
  const routeActions = useProjectRouteActions({
    apiUrl,
    visibleProjectId: activeProjectId || projectId,
    setProjectScopedRouteState,
  });
  const removeProjectWorkspace = useWorkspaceStateStore(
    (state) => state.removeProjectWorkspace,
  );

  const activateProject = useCallback(
    async (project: ProjectRead, options?: ProjectActionOptions) => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const requestProjectId = activeProjectId || projectId;
      mutations.upsertProject(project, { apiUrl: requestApiUrl });
      await routeActions.selectProjectForVisibleScope(project.id, {
        apiUrl: requestApiUrl,
        projectId: requestProjectId,
      });
    },
    [activeProjectId, apiUrl, mutations, projectId, routeActions],
  );

  const createProject = useCallback(
    async (
      name: string,
      options?: CreateProjectOptions,
    ): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const requestProjectId = activeProjectId || projectId;
      const project = await mutations.createProject(name, {
        apiUrl: requestApiUrl,
      });
      if (options?.select) {
        await routeActions.selectProjectForVisibleScope(project.id, {
          apiUrl: requestApiUrl,
          projectId: requestProjectId,
        });
      }
      return project;
    },
    [activeProjectId, apiUrl, mutations, projectId, routeActions],
  );

  const ensureProjectByName = useCallback(
    async (
      name: string,
      options?: EnsureProjectByNameOptions,
    ): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const requestProjectId = activeProjectId || projectId;
      const project = await mutations.ensureProjectByName(name, {
        apiUrl: requestApiUrl,
      });
      if (options?.select) {
        await routeActions.selectProjectForVisibleScope(project.id, {
          apiUrl: requestApiUrl,
          projectId: requestProjectId,
        });
      }
      return project;
    },
    [activeProjectId, apiUrl, mutations, projectId, routeActions],
  );

  const deleteProject = useCallback(
    async (targetProjectId: string): Promise<void> => {
      const requestApiUrl = apiUrl;
      const visibleProjectIdAtRequest = activeProjectId || projectId;
      const targetWasVisible = visibleProjectIdAtRequest === targetProjectId;
      const remainingProjects = await mutations.deleteProject(targetProjectId);
      removeProjectWorkspace(targetProjectId);

      if (!targetWasVisible) {
        return;
      }

      await routeActions.applyProjectDeleteRouteFallback({
        deletedProjectId: targetProjectId,
        fallbackProjectId: remainingProjects?.[0]?.id ?? null,
        requestApiUrl,
        visibleProjectIdAtRequest,
      });
    },
    [
      activeProjectId,
      apiUrl,
      mutations,
      projectId,
      removeProjectWorkspace,
      routeActions,
    ],
  );

  return useMemo<ProjectActions>(
    () => ({
      activateProject,
      createProject,
      deleteProject,
      ensureProjectByName,
      isCreatingProject: mutations.isCreatingProject,
      isDeletingProject: mutations.isDeletingProject,
      isRenamingProject: mutations.isRenamingProject,
      refreshProjectDocuments: mutations.refreshProjectDocuments,
      renameProject: mutations.renameProject,
      selectProject: routeActions.selectProject,
    }),
    [
      activateProject,
      createProject,
      deleteProject,
      ensureProjectByName,
      mutations.isCreatingProject,
      mutations.isDeletingProject,
      mutations.isRenamingProject,
      mutations.refreshProjectDocuments,
      mutations.renameProject,
      routeActions.selectProject,
    ],
  );
}
