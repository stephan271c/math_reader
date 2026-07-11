"use client";

import { useCallback, useMemo } from "react";

import type { ProjectRead } from "@/lib/backend-api";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProjectMutations } from "@/hooks/use-project-mutations";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useChatRunRegistryCommands } from "@/sections/chat/run/active-chat-run";

interface ProjectActionOptions {
  apiUrl?: string;
}

interface CreateProjectOptions extends ProjectActionOptions {
  preservePendingNewThreadSubmission?: boolean;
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
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
  startNewThreadInProject: (projectId: string) => Promise<void>;
}

export function useProjectActions(): ProjectActions {
  const { activeProjectId, apiUrl } = useWorkspaceScope();
  const navigation = useWorkspaceNavigation();
  const { retireRunsForProject } = useChatRunRegistryCommands();
  const mutations = useProjectMutations({
    activeProjectId,
    apiUrl,
    retireRunsForProject,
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
      const selectionIntent = navigation.prepareProjectSelectionIntent(
        options?.select && !options.preservePendingNewThreadSubmission
          ? {
              requestApiUrl,
              type: "select-created-project",
            }
          : { type: "none" },
      );
      const project = await mutations.createProject(name, {
        apiUrl: requestApiUrl,
      });
      await navigation.afterProjectSelected(project, selectionIntent);
      return project;
    },
    [apiUrl, mutations, navigation],
  );

  const ensureProjectByName = useCallback(
    async (
      name: string,
      options?: EnsureProjectByNameOptions,
    ): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const selectionIntent = navigation.prepareProjectSelectionIntent(
        options?.select
          ? {
              requestApiUrl,
              type: "select-ensured-project",
            }
          : { type: "none" },
      );
      const project = await mutations.ensureProjectByName(name, {
        apiUrl: requestApiUrl,
      });
      await navigation.afterProjectSelected(project, selectionIntent);
      return project;
    },
    [apiUrl, mutations, navigation],
  );

  const deleteProject = useCallback(
    async (targetProjectId: string): Promise<void> => {
      const applyDeleteFallback =
        navigation.prepareProjectDeleteFallbackForCurrentWorkspace({
          deletedProjectId: targetProjectId,
        });
      const remainingProjects = await mutations.deleteProject(targetProjectId);
      removeProjectWorkspace(targetProjectId);

      await applyDeleteFallback({
        fallbackProjectId: remainingProjects?.[0]?.id ?? null,
      });
    },
    [mutations, navigation, removeProjectWorkspace],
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
      selectProjectThread: (projectId: string, threadId: string) =>
        navigation.selectProjectThread(projectId, threadId),
      startNewThreadInProject: (projectId: string) =>
        navigation.startNewThreadInProject(projectId),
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
      navigation,
    ],
  );
}
