"use client";

import { useCallback, useMemo } from "react";

import type { ProjectActions } from "@/hooks/use-project-actions";
import type { ProjectRead } from "@/lib/api/backend";
import type { ProjectNavigationProject } from "@/sections/navigation/project-management-controls";
import { useProjectDeleteDialog } from "@/sections/navigation/use-project-delete-dialog";
import { useProjectRenameAction } from "@/sections/navigation/use-project-rename-action";

type ProjectActionTarget = Pick<ProjectRead, "id" | "name">;

export interface ProjectDeleteDialogView {
  confirmDelete: () => void;
  deletePending: boolean;
  handleDeleteDialogOpenChange: (open: boolean) => void;
  pendingDeleteProject: ProjectNavigationProject | null;
}

interface UseProjectManagementActionsOptions {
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

export function useProjectManagementActions({
  apiUrl,
  onDeleteSuccess,
  projectActions,
  projects,
  resetKey = null,
}: UseProjectManagementActionsOptions) {
  const renameAction = useProjectRenameAction({
    apiUrl,
    projectActions,
    projects,
    resetKey,
  });
  const rawDeleteDialog = useProjectDeleteDialog({
    apiUrl,
    onDeleteSuccess,
    projectActions,
    projects,
    resetKey,
  });
  const { cancelRename } = renameAction;
  const {
    confirmDelete,
    deletePending,
    handleDeleteDialogOpenChange,
    pendingDeleteProject,
    startDelete,
  } = rawDeleteDialog;

  const deleteDialog = useMemo<ProjectDeleteDialogView>(
    () => ({
      confirmDelete,
      deletePending,
      handleDeleteDialogOpenChange,
      pendingDeleteProject,
    }),
    [
      confirmDelete,
      deletePending,
      handleDeleteDialogOpenChange,
      pendingDeleteProject,
    ],
  );

  const requestDelete = useCallback(
    (project: ProjectActionTarget) => {
      cancelRename();
      startDelete(project);
    },
    [cancelRename, startDelete],
  );

  return useMemo(
    () => ({
      beginProjectAction: cancelRename,
      deleteDialog,
      renameAction,
      requestDelete,
    }),
    [cancelRename, deleteDialog, renameAction, requestDelete],
  );
}
