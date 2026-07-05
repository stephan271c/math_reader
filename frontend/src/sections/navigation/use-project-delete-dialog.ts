"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";

import type { ProjectActions } from "@/hooks/use-project-actions";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import type { ProjectNavigationProject } from "@/sections/navigation/project-management-controls";

type ProjectActionTarget = Pick<ProjectRead, "id" | "name">;

interface ProjectActionRequest {
  apiUrl: string;
  projectId: string;
}

interface UseProjectDeleteDialogOptions {
  apiUrl: string;
  onDeleteSuccess?: (project: ProjectNavigationProject) => void;
  projectActions: Pick<
    ProjectActions,
    "deleteProject" | "isDeletingProject"
  >;
  projects: readonly ProjectActionTarget[];
  resetKey?: string | null;
}

function projectIdentity(
  project: ProjectActionTarget,
): ProjectNavigationProject {
  return { id: project.id, name: project.name };
}

export function useProjectDeleteDialog({
  apiUrl,
  onDeleteSuccess,
  projectActions,
  projects,
  resetKey = null,
}: UseProjectDeleteDialogOptions) {
  const [pendingDeleteProject, setPendingDeleteProject] =
    useState<ProjectNavigationProject | null>(null);
  const [deleteRequest, setDeleteRequest] =
    useState<ProjectActionRequest | null>(null);
  const deleteRequestRef = useRef<ProjectActionRequest | null>(null);

  const clearDeleteRequest = useCallback(() => {
    deleteRequestRef.current = null;
    setDeleteRequest(null);
  }, []);

  const closeDeleteDialog = useCallback(() => {
    setPendingDeleteProject(null);
    clearDeleteRequest();
  }, [clearDeleteRequest]);

  useEffect(() => {
    closeDeleteDialog();
  }, [apiUrl, closeDeleteDialog, resetKey]);

  useEffect(() => {
    const projectIds = new Set(projects.map((project) => project.id));
    if (
      pendingDeleteProject &&
      !deleteRequest &&
      !projectIds.has(pendingDeleteProject.id)
    ) {
      setPendingDeleteProject(null);
    }
  }, [deleteRequest, pendingDeleteProject, projects]);

  const startDelete = useCallback((project: ProjectActionTarget) => {
    setPendingDeleteProject(projectIdentity(project));
  }, []);

  const confirmDelete = useCallback(() => {
    if (
      !pendingDeleteProject ||
      projectActions.isDeletingProject ||
      deleteRequestRef.current
    ) {
      return;
    }

    const project = pendingDeleteProject;
    const action = { apiUrl, projectId: project.id };
    deleteRequestRef.current = action;
    setDeleteRequest(action);
    void projectActions
      .deleteProject(project.id)
      .then(() => {
        if (deleteRequestRef.current !== action) {
          return;
        }
        clearDeleteRequest();
        setPendingDeleteProject(null);
        toast.success("Project deleted", {
          description: "The project and its project threads were removed.",
        });
        onDeleteSuccess?.(project);
      })
      .catch((error) => {
        if (deleteRequestRef.current !== action) {
          return;
        }
        clearDeleteRequest();
        logApiError("Failed to delete project", error);
        const message =
          error instanceof Error ? error.message : "Project deletion failed.";
        toast.error("Could not delete project", {
          description: message,
        });
      });
  }, [
    apiUrl,
    clearDeleteRequest,
    onDeleteSuccess,
    pendingDeleteProject,
    projectActions,
  ]);

  const deletePending =
    projectActions.isDeletingProject || deleteRequest !== null;

  const handleDeleteDialogOpenChange = useCallback(
    (open: boolean) => {
      if (!open && !deletePending) {
        closeDeleteDialog();
      }
    },
    [closeDeleteDialog, deletePending],
  );

  return useMemo(
    () => ({
      confirmDelete,
      deletePending,
      handleDeleteDialogOpenChange,
      pendingDeleteProject,
      startDelete,
    }),
    [
      confirmDelete,
      deletePending,
      handleDeleteDialogOpenChange,
      pendingDeleteProject,
      startDelete,
    ],
  );
}
