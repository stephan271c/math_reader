"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useMemo,
  type ReactNode,
} from "react";

import type { ProjectRead } from "@/lib/api/backend";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { useProjectMutations } from "@/hooks/use-project-mutations";
import { useSessionChatRuntimeDestructiveActions } from "@/sections/chat/runtime/session-chat-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";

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
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
}

const ProjectActionsContext = createContext<ProjectActions | undefined>(
  undefined,
);

export function ProjectActionsProvider({ children }: { children: ReactNode }) {
  const { apiUrl } = useWorkspaceScope();
  const navigation = useWorkspaceNavigation();
  const { detachProjectReaders } = useSessionChatRuntimeDestructiveActions();
  const removeProjectWorkspace = useWorkspaceStateStore(
    (state) => state.removeProjectWorkspace,
  );
  const mutations = useProjectMutations({
    apiUrl,
    completeProjectDelete: navigation.completeProjectDelete,
    completeProjectSelection: navigation.afterProjectSelected,
    removeProjectWorkspace,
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
    async (projectId: string): Promise<void> => {
      await mutateDeleteProject(projectId, {
        afterDeleteConfirmed: () => detachProjectReaders({ apiUrl, projectId }),
        captureDelete: () =>
          navigation.captureProjectDelete({
            deletedProjectId: projectId,
          }),
      });
    },
    [apiUrl, detachProjectReaders, mutateDeleteProject, navigation],
  );

  const actions = useMemo<ProjectActions>(
    () => ({
      createProject,
      deleteProject,
      ensureProjectByName,
      isCreatingProject: mutations.isCreatingProject,
      isDeletingProject: mutations.isDeletingProject,
      isRenamingProject: mutations.isRenamingProject,
      renameProject: mutations.renameProject,
    }),
    [
      createProject,
      deleteProject,
      ensureProjectByName,
      mutations.isCreatingProject,
      mutations.isDeletingProject,
      mutations.isRenamingProject,
      mutations.renameProject,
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
