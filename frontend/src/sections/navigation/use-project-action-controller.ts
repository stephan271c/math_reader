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

interface UseProjectActionControllerOptions {
  apiUrl: string;
  onDeleteSuccess?: (project: ProjectNavigationProject) => void;
  projectActions: Pick<
    ProjectActions,
    | "deleteProject"
    | "isDeletingProject"
    | "isRenamingProject"
    | "renameProject"
  >;
  projects: readonly ProjectActionTarget[];
  resetKey?: string | null;
}

function projectIdentity(
  project: ProjectActionTarget,
): ProjectNavigationProject {
  return { id: project.id, name: project.name };
}

function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

export function useProjectActionController({
  apiUrl,
  onDeleteSuccess,
  projectActions,
  projects,
  resetKey = null,
}: UseProjectActionControllerOptions) {
  const [renamingProjectId, setRenamingProjectId] = useState<string | null>(
    null,
  );
  const [renameName, setRenameName] = useState("");
  const [pendingDeleteProject, setPendingDeleteProject] =
    useState<ProjectNavigationProject | null>(null);
  const [renameRequest, setRenameRequest] =
    useState<ProjectActionRequest | null>(null);
  const [deleteRequest, setDeleteRequest] =
    useState<ProjectActionRequest | null>(null);
  const renameRequestRef = useRef<ProjectActionRequest | null>(null);
  const deleteRequestRef = useRef<ProjectActionRequest | null>(null);

  const clearRenameRequest = useCallback(() => {
    renameRequestRef.current = null;
    setRenameRequest(null);
  }, []);

  const clearDeleteRequest = useCallback(() => {
    deleteRequestRef.current = null;
    setDeleteRequest(null);
  }, []);

  const cancelRename = useCallback(() => {
    clearRenameRequest();
    setRenamingProjectId(null);
    setRenameName("");
  }, [clearRenameRequest]);

  useEffect(() => {
    setRenamingProjectId(null);
    setRenameName("");
    setPendingDeleteProject(null);
    clearRenameRequest();
    clearDeleteRequest();
  }, [apiUrl, clearDeleteRequest, clearRenameRequest, resetKey]);

  useEffect(() => {
    const projectIds = new Set(projects.map((project) => project.id));
    if (
      renamingProjectId &&
      !renameRequest &&
      !projectIds.has(renamingProjectId)
    ) {
      setRenamingProjectId(null);
      setRenameName("");
    }
    if (
      pendingDeleteProject &&
      !deleteRequest &&
      !projectIds.has(pendingDeleteProject.id)
    ) {
      setPendingDeleteProject(null);
    }
  }, [
    deleteRequest,
    pendingDeleteProject,
    projects,
    renameRequest,
    renamingProjectId,
  ]);

  const startRename = useCallback(
    (project: ProjectActionTarget) => {
      clearRenameRequest();
      setPendingDeleteProject(null);
      setRenamingProjectId(project.id);
      setRenameName(project.name);
    },
    [clearRenameRequest],
  );

  const submitRename = useCallback(
    (project: ProjectActionTarget) => {
      if (
        renamingProjectId !== project.id ||
        projectActions.isRenamingProject ||
        renameRequestRef.current
      ) {
        return;
      }
      const projectName = normalizeProjectNameDraft(renameName);
      if (
        !projectName ||
        projectName === normalizeProjectNameDraft(project.name)
      ) {
        cancelRename();
        return;
      }

      const action = { apiUrl, projectId: project.id };
      renameRequestRef.current = action;
      setRenameRequest(action);
      void projectActions
        .renameProject(project.id, projectName)
        .then(() => {
          if (renameRequestRef.current !== action) {
            return;
          }
          clearRenameRequest();
          setRenamingProjectId(null);
          setRenameName("");
        })
        .catch((error) => {
          if (renameRequestRef.current !== action) {
            return;
          }
          clearRenameRequest();
          logApiError("Failed to rename project", error);
          const message =
            error instanceof Error ? error.message : "Project rename failed.";
          toast.error("Could not rename project", {
            description: message,
          });
        });
    },
    [
      apiUrl,
      cancelRename,
      clearRenameRequest,
      projectActions,
      renameName,
      renamingProjectId,
    ],
  );

  const startDelete = useCallback(
    (project: ProjectActionTarget) => {
      setRenamingProjectId(null);
      setRenameName("");
      clearRenameRequest();
      setPendingDeleteProject(projectIdentity(project));
    },
    [clearRenameRequest],
  );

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
  const renamePending =
    projectActions.isRenamingProject || renameRequest !== null;

  const handleDeleteDialogOpenChange = useCallback(
    (open: boolean) => {
      if (!open && !deletePending) {
        setPendingDeleteProject(null);
        clearDeleteRequest();
      }
    },
    [clearDeleteRequest, deletePending],
  );

  return useMemo(
    () => ({
      cancelRename,
      confirmDelete,
      deletePending,
      handleDeleteDialogOpenChange,
      pendingDeleteProject,
      renameName,
      renamePending,
      renamingProjectId,
      setRenameName,
      startDelete,
      startRename,
      submitRename,
    }),
    [
      cancelRename,
      confirmDelete,
      deletePending,
      handleDeleteDialogOpenChange,
      pendingDeleteProject,
      renameName,
      renamePending,
      renamingProjectId,
      startDelete,
      startRename,
      submitRename,
    ],
  );
}
