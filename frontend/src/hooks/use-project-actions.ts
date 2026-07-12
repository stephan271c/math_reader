"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useMemo,
  type ReactNode,
} from "react";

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
  isDeletingProject: (projectId: string) => boolean;
  isRenamingProject: (projectId: string) => boolean;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  selectProject: (projectId: string) => Promise<void>;
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
  startNewThreadInProject: (projectId: string) => Promise<void>;
}

const ProjectActionsContext = createContext<ProjectActions | undefined>(
  undefined,
);

export function ProjectActionsProvider({ children }: { children: ReactNode }) {
  const { activeProjectId, apiUrl } = useWorkspaceScope();
  const navigation = useWorkspaceNavigation();
  const { retireRunsForProject } = useChatRunRegistryCommands();
  const removeProjectWorkspace = useWorkspaceStateStore(
    (state) => state.removeProjectWorkspace,
  );
  const mutations = useProjectMutations({
    activeProjectId,
    apiUrl,
    completeProjectDelete: navigation.completeProjectDelete,
    completeProjectSelection: navigation.afterProjectSelected,
    removeProjectWorkspace,
    retireRunsForProject,
  });
  const {
    createProject: mutateCreateProject,
    deleteProject: mutateDeleteProject,
    ensureProjectByName: mutateEnsureProjectByName,
  } = mutations;

  const createProject = useCallback(
    (name: string, options?: CreateProjectOptions): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      const shouldSelect =
        options?.select && !options.preservePendingNewThreadSubmission;
      return mutateCreateProject(name, {
        apiUrl: requestApiUrl,
        captureSelection: shouldSelect
          ? () =>
              navigation.captureProjectSelection({
                requestApiUrl,
                type: "select-created-project",
              })
          : undefined,
      });
    },
    [apiUrl, mutateCreateProject, navigation],
  );

  const ensureProjectByName = useCallback(
    (
      name: string,
      options?: EnsureProjectByNameOptions,
    ): Promise<ProjectRead> => {
      const requestApiUrl = options?.apiUrl ?? apiUrl;
      return mutateEnsureProjectByName(name, {
        apiUrl: requestApiUrl,
        captureSelection: options?.select
          ? () =>
              navigation.captureProjectSelection({
                requestApiUrl,
                type: "select-ensured-project",
              })
          : undefined,
      });
    },
    [apiUrl, mutateEnsureProjectByName, navigation],
  );

  const deleteProject = useCallback(
    (projectId: string): Promise<void> => {
      return mutateDeleteProject(projectId, {
        captureDelete: () =>
          navigation.captureProjectDelete({
            deletedProjectId: projectId,
          }),
      });
    },
    [mutateDeleteProject, navigation],
  );

  const actions = useMemo<ProjectActions>(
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
      selectProjectThread: navigation.selectProjectThread,
      startNewThreadInProject: navigation.startNewThreadInProject,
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

  return createElement(
    ProjectActionsContext.Provider,
    { value: actions },
    children,
  );
}

export function useProjectActions(): ProjectActions {
  const context = use(ProjectActionsContext);
  if (!context) {
    throw new Error(
      "useProjectActions must be used within a ProjectActionsProvider",
    );
  }
  return context;
}
