"use client";

import { useCallback, useMemo } from "react";

import type { ProjectRead } from "@/lib/backend-api";
import { useProjectMutations } from "@/hooks/use-project-mutations";
import { useProjectRouteActions } from "@/hooks/use-project-route-actions";
import type { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";

type SetProjectScopedRouteState = ReturnType<
  typeof useWorkspaceRouteState
>["setProjectScopedRouteState"];

interface UseProjectActionsOptions {
  activeProjectId: string;
  apiUrl: string;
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
  ) => Promise<ProjectRead | null>;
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
  setProjectScopedRouteState,
}: UseProjectActionsOptions): ProjectActions {
  const mutations = useProjectMutations({
    activeProjectId,
    apiUrl,
  });
  const routeActions = useProjectRouteActions({
    apiUrl,
    setProjectScopedRouteState,
  });

  const activateProject = useCallback(
    async (project: ProjectRead, options?: ProjectActionOptions) => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      mutations.upsertProject(project, { apiUrl: requestApiUrl });
      await routeActions.selectProjectForVisibleApi(project.id, requestApiUrl);
    },
    [apiUrl, mutations, routeActions],
  );

  const createProject = useCallback(
    async (
      name: string,
      options?: CreateProjectOptions,
    ): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const project = await mutations.createProject(name, {
        apiUrl: requestApiUrl,
      });
      if (options?.select) {
        await routeActions.selectProjectForVisibleApi(
          project.id,
          requestApiUrl,
        );
      }
      return project;
    },
    [apiUrl, mutations, routeActions],
  );

  const ensureProjectByName = useCallback(
    async (
      name: string,
      options?: EnsureProjectByNameOptions,
    ): Promise<ProjectRead | null> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const project = await mutations.ensureProjectByName(name, {
        apiUrl: requestApiUrl,
      });
      if (
        options?.select &&
        !(await routeActions.selectProjectForVisibleApi(
          project.id,
          requestApiUrl,
        ))
      ) {
        return null;
      }
      return project;
    },
    [apiUrl, mutations, routeActions],
  );

  return useMemo<ProjectActions>(
    () => ({
      activateProject,
      createProject,
      deleteProject: mutations.deleteProject,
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
      ensureProjectByName,
      mutations.deleteProject,
      mutations.isCreatingProject,
      mutations.isDeletingProject,
      mutations.isRenamingProject,
      mutations.refreshProjectDocuments,
      mutations.renameProject,
      routeActions.selectProject,
    ],
  );
}
