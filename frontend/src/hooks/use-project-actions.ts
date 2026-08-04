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
import { useSessionCleanup } from "@/sections/chat/runtime/session-chat-runtime";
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
  const {
    afterProjectSelected,
    captureProjectDelete,
    captureProjectSelection,
    completeProjectDelete,
  } = useWorkspaceNavigation();
  const { detachProjectReaders } = useSessionCleanup();
  const removeProjectWorkspace = useWorkspaceStateStore(
    (state) => state.removeProjectWorkspace,
  );
  const mutations = useProjectMutations({
    apiUrl,
    completeProjectDelete,
    completeProjectSelection: afterProjectSelected,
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
              captureProjectSelection({
                requestApiUrl,
                type: "select-created-project",
              })
          : undefined,
      });
    },
    [apiUrl, captureProjectSelection, mutateCreateProject],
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
              captureProjectSelection({
                requestApiUrl,
                type: "select-ensured-project",
              })
          : undefined,
      });
    },
    [apiUrl, captureProjectSelection, mutateEnsureProjectByName],
  );

  const deleteProject = useCallback(
    async (projectId: string): Promise<void> => {
      await mutateDeleteProject(projectId, {
        afterDeleteConfirmed: () => detachProjectReaders({ apiUrl, projectId }),
        captureDelete: () =>
          captureProjectDelete({
            deletedProjectId: projectId,
          }),
      });
    },
    [apiUrl, captureProjectDelete, detachProjectReaders, mutateDeleteProject],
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
