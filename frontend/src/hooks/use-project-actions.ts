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

interface CreateProjectOptions {
  preservePendingNewThreadSubmission?: boolean;
  select?: boolean;
}

export interface EnsureProjectByNameOptions {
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
      const shouldSelect =
        options?.select && !options.preservePendingNewThreadSubmission;
      return mutateCreateProject(name, {
        captureSelection: shouldSelect
          ? () =>
              captureProjectSelection({
                type: "select-created-project",
              })
          : undefined,
      });
    },
    [captureProjectSelection, mutateCreateProject],
  );

  const ensureProjectByName = useCallback(
    (
      name: string,
      options?: EnsureProjectByNameOptions,
    ): Promise<ProjectRead> => {
      return mutateEnsureProjectByName(name, {
        captureSelection: options?.select
          ? () =>
              captureProjectSelection({
                type: "select-ensured-project",
              })
          : undefined,
      });
    },
    [captureProjectSelection, mutateEnsureProjectByName],
  );

  const deleteProject = useCallback(
    async (projectId: string): Promise<void> => {
      await mutateDeleteProject(projectId, {
        afterDeleteConfirmed: () => detachProjectReaders({ projectId }),
        captureDelete: () =>
          captureProjectDelete({
            deletedProjectId: projectId,
          }),
      });
    },
    [captureProjectDelete, detachProjectReaders, mutateDeleteProject],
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
