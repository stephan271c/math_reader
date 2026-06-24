"use client";

import { useCallback, useRef } from "react";
import { toast } from "sonner";

import {
  projectDeletionLeavesWorkspaceEmpty,
  type ProjectSwitcherCreateState,
  type ProjectSwitcherDeleteState,
  type ProjectSwitcherProject,
  type ProjectSwitcherRenameState,
} from "@/components/navigation/project-switcher-state";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";

type CreateMutationActions = {
  submitCreateFailed: () => void;
  submitCreateStarted: () => void;
  submitCreateSucceeded: () => void;
};

type RenameMutationActions = {
  submitRenameFailed: () => void;
  submitRenameStarted: () => void;
};

type DeleteMutationActions = {
  confirmDeleteFailed: () => void;
  confirmDeleteStarted: () => void;
  confirmDeleteSucceeded: (workspaceRequiresProject: boolean) => void;
};

export function useProjectSwitcherCreateMutation({
  actions,
  createProject,
}: {
  actions: CreateMutationActions;
  createProject: (name: string) => Promise<ProjectRead>;
}) {
  return useCallback(
    async (createState: ProjectSwitcherCreateState) => {
      const name = createState.name.trim();
      if (!name || createState.pending) return;

      actions.submitCreateStarted();
      try {
        await createProject(name);
        actions.submitCreateSucceeded();
      } catch (error) {
        logApiError("Failed to create project", error);
        const message =
          error instanceof Error ? error.message : "Project creation failed.";
        toast.error("Could not create project", {
          description: message,
        });
        actions.submitCreateFailed();
      }
    },
    [actions, createProject],
  );
}

export function useProjectSwitcherRenameMutation({
  actions,
  renameProject,
}: {
  actions: RenameMutationActions;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
}) {
  return useCallback(
    async (renameState: ProjectSwitcherRenameState): Promise<boolean> => {
      const name = renameState.name.trim();
      if (renameState.pending) {
        return false;
      }

      actions.submitRenameStarted();
      try {
        await renameProject(renameState.project.id, name);
        return true;
      } catch (error) {
        logApiError("Failed to rename project", error);
        const message =
          error instanceof Error ? error.message : "Project rename failed.";
        toast.error("Could not rename project", {
          description: message,
        });
        actions.submitRenameFailed();
        return false;
      }
    },
    [actions, renameProject],
  );
}

export function useProjectSwitcherDeleteMutation({
  actions,
  deleteProject,
  projects,
}: {
  actions: DeleteMutationActions;
  deleteProject: (projectId: string) => Promise<void>;
  projects: ProjectSwitcherProject[];
}) {
  const projectsRef = useRef(projects);
  projectsRef.current = projects;

  return useCallback(
    async (deleteState: ProjectSwitcherDeleteState) => {
      if (deleteState.pending) return;

      const targetProject = deleteState.project;
      actions.confirmDeleteStarted();
      try {
        await deleteProject(targetProject.id);
        const workspaceRequiresProject = projectDeletionLeavesWorkspaceEmpty(
          projectsRef.current,
          targetProject.id,
        );
        actions.confirmDeleteSucceeded(workspaceRequiresProject);
        toast.success("Project deleted", {
          description: "The project and its project threads were removed.",
        });
      } catch (error) {
        logApiError("Failed to delete project", error);
        const message =
          error instanceof Error ? error.message : "Project deletion failed.";
        toast.error("Could not delete project", {
          description: message,
        });
        actions.confirmDeleteFailed();
      }
    },
    [actions, deleteProject],
  );
}
