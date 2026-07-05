"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import type { ProjectActions } from "@/hooks/use-project-actions";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import type { ProjectNavigationProject } from "@/sections/navigation/project-management-controls";
import { useProjectActionRequestToken } from "@/sections/navigation/use-project-action-request-token";

type ProjectActionTarget = Pick<ProjectRead, "id" | "name">;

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
  const {
    begin: beginDeleteRequest,
    clear: clearDeleteRequest,
    hasCurrent: hasDeleteRequest,
    isCurrent: isCurrentDeleteRequest,
    pending: deleteRequestPending,
  } = useProjectActionRequestToken();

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
      !deleteRequestPending &&
      !projectIds.has(pendingDeleteProject.id)
    ) {
      setPendingDeleteProject(null);
    }
  }, [deleteRequestPending, pendingDeleteProject, projects]);

  const startDelete = useCallback((project: ProjectActionTarget) => {
    setPendingDeleteProject(projectIdentity(project));
  }, []);

  const confirmDelete = useCallback(() => {
    if (
      !pendingDeleteProject ||
      projectActions.isDeletingProject ||
      hasDeleteRequest()
    ) {
      return;
    }

    const project = pendingDeleteProject;
    const action = beginDeleteRequest({ apiUrl, projectId: project.id });
    void projectActions
      .deleteProject(project.id)
      .then(() => {
        if (!isCurrentDeleteRequest(action)) {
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
        if (!isCurrentDeleteRequest(action)) {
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
    beginDeleteRequest,
    clearDeleteRequest,
    hasDeleteRequest,
    isCurrentDeleteRequest,
    onDeleteSuccess,
    pendingDeleteProject,
    projectActions,
  ]);

  const deletePending =
    projectActions.isDeletingProject || deleteRequestPending;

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
