"use client";

import { useCallback, useMemo } from "react";

import type { ProjectRead } from "@/lib/backend-api";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProjectMutations } from "@/hooks/use-project-mutations";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";

interface ProjectActionOptions {
  apiUrl?: string;
}

interface CreateProjectOptions extends ProjectActionOptions {
  preserveNoThreadDraft?: boolean;
  select?: boolean;
}

export interface EnsureProjectByNameOptions extends ProjectActionOptions {
  select?: boolean;
}

export interface ProjectActions {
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
  selectProjectForNewThread: (projectId: string) => Promise<void>;
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
}

export function useProjectActions(): ProjectActions {
  const { activeProjectId, apiUrl, requestedProjectId } = useWorkspaceScope();
  const navigation = useWorkspaceNavigation();
  const mutations = useProjectMutations({
    activeProjectId,
    apiUrl,
  });
  const removeProjectWorkspace = useWorkspaceStateStore(
    (state) => state.removeProjectWorkspace,
  );

  const createProject = useCallback(
    async (
      name: string,
      options?: CreateProjectOptions,
    ): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const requestProjectId = activeProjectId || requestedProjectId;
      const project = await mutations.createProject(name, {
        apiUrl: requestApiUrl,
      });
      if (options?.select && !options.preserveNoThreadDraft) {
        await navigation.selectProjectForVisibleScope(project.id, {
          apiUrl: requestApiUrl,
          projectId: requestProjectId,
        });
      }
      return project;
    },
    [activeProjectId, apiUrl, mutations, navigation, requestedProjectId],
  );

  const ensureProjectByName = useCallback(
    async (
      name: string,
      options?: EnsureProjectByNameOptions,
    ): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const requestProjectId = activeProjectId || requestedProjectId;
      const project = await mutations.ensureProjectByName(name, {
        apiUrl: requestApiUrl,
      });
      if (options?.select) {
        await navigation.selectProjectForVisibleScope(project.id, {
          apiUrl: requestApiUrl,
          projectId: requestProjectId,
        });
      }
      return project;
    },
    [activeProjectId, apiUrl, mutations, navigation, requestedProjectId],
  );

  const deleteProject = useCallback(
    async (targetProjectId: string): Promise<void> => {
      const requestApiUrl = apiUrl;
      const visibleProjectIdAtRequest = activeProjectId || requestedProjectId;
      const targetWasVisible = visibleProjectIdAtRequest === targetProjectId;
      const remainingProjects = await mutations.deleteProject(targetProjectId);
      removeProjectWorkspace(targetProjectId);

      if (!targetWasVisible) {
        return;
      }

      await navigation.applyProjectDeleteRouteFallback({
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
      navigation,
      requestedProjectId,
      removeProjectWorkspace,
    ],
  );

  return useMemo<ProjectActions>(
    () => ({
      createProject,
      deleteProject,
      ensureProjectByName,
      isCreatingProject: mutations.isCreatingProject,
      isDeletingProject: mutations.isDeletingProject,
      isRenamingProject: mutations.isRenamingProject,
      refreshProjectDocuments: mutations.refreshProjectDocuments,
      renameProject: mutations.renameProject,
      selectProject: navigation.selectProject,
      selectProjectForNewThread: (projectId: string) =>
        navigation.startNewThreadInProject(projectId),
      selectProjectThread: (projectId: string, threadId: string) =>
        navigation.selectProjectThread(projectId, threadId),
    }),
    [
      createProject,
      deleteProject,
      ensureProjectByName,
      mutations.isCreatingProject,
      mutations.isDeletingProject,
      mutations.isRenamingProject,
      mutations.refreshProjectDocuments,
      mutations.renameProject,
      navigation.selectProject,
      navigation.selectProjectThread,
      navigation.startNewThreadInProject,
    ],
  );
}
