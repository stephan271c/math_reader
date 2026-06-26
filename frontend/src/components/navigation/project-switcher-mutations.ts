"use client";

import { type Dispatch, useCallback, useEffect, useRef } from "react";
import { toast } from "sonner";

import {
  normalizeProjectNameDraft,
  projectDeletionLeavesWorkspaceEmpty,
  type ProjectSwitcherAction,
  type ProjectSwitcherCreateState,
  type ProjectSwitcherDeleteState,
  type ProjectSwitcherProject,
  type ProjectSwitcherRenameState,
} from "@/components/navigation/project-switcher-state";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";

export function useProjectSwitcherCreateMutation({
  createProject,
  dispatch,
}: {
  createProject: (name: string) => Promise<ProjectRead>;
  dispatch: Dispatch<ProjectSwitcherAction>;
}) {
  return useCallback(
    async (createState: ProjectSwitcherCreateState) => {
      const name = normalizeProjectNameDraft(createState.name);
      if (!name || createState.pending) return;

      dispatch({ type: "beginCreatePending" });
      try {
        await createProject(name);
        dispatch({ type: "completeCreate" });
      } catch (error) {
        logApiError("Failed to create project", error);
        const message =
          error instanceof Error ? error.message : "Project creation failed.";
        toast.error("Could not create project", {
          description: message,
        });
        dispatch({ type: "finishCreatePending" });
      }
    },
    [createProject, dispatch],
  );
}

export function useProjectSwitcherRenameMutation({
  dispatch,
  renameProject,
}: {
  dispatch: Dispatch<ProjectSwitcherAction>;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
}) {
  return useCallback(
    async (renameState: ProjectSwitcherRenameState): Promise<boolean> => {
      const name = normalizeProjectNameDraft(renameState.name);
      if (renameState.pending) {
        return false;
      }
      if (!name) {
        return false;
      }

      dispatch({ type: "beginRenamePending" });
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
        dispatch({ type: "finishMutationPending" });
        return false;
      }
    },
    [dispatch, renameProject],
  );
}

export function useProjectSwitcherDeleteMutation({
  deleteProject,
  dispatch,
  projects,
}: {
  deleteProject: (projectId: string) => Promise<void>;
  dispatch: Dispatch<ProjectSwitcherAction>;
  projects: ProjectSwitcherProject[];
}) {
  const projectsRef = useRef(projects);

  useEffect(() => {
    projectsRef.current = projects;
  }, [projects]);

  return useCallback(
    async (deleteState: ProjectSwitcherDeleteState) => {
      if (deleteState.pending) return;

      const targetProject = deleteState.project;
      dispatch({ type: "beginDeletePending" });
      try {
        await deleteProject(targetProject.id);
        const workspaceRequiresProject = projectDeletionLeavesWorkspaceEmpty(
          projectsRef.current,
          targetProject.id,
        );
        dispatch({
          type: "completeDelete",
          workspaceRequiresProject,
        });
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
        dispatch({ type: "finishMutationPending" });
      }
    },
    [deleteProject, dispatch],
  );
}
