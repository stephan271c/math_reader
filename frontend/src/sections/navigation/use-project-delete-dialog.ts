"use client";

import { useCallback, useMemo, useState } from "react";
import { toast } from "sonner";

import type { ProjectActions } from "@/hooks/use-project-actions";
import { useLatestRef } from "@/hooks/use-latest-ref";
import type { ProjectRead } from "@/lib/api/backend";
import { toDestructiveChatCommandError } from "@/lib/chat/command-errors";
import { logApiError } from "@/lib/frontend-logger";
import type { ProjectNavigationProject } from "@/sections/navigation/project-management-controls";

type ProjectActionTarget = Pick<ProjectRead, "id" | "name">;

type ProjectDeleteDraft = ProjectNavigationProject & {
  scope: object;
};

interface UseProjectDeleteDialogOptions {
  apiUrl: string;
  onDeleteSuccess?: (project: ProjectNavigationProject) => void;
  projectActions: Pick<ProjectActions, "deleteProject" | "isDeletingProject">;
  projects: readonly ProjectActionTarget[];
  resetKey?: string | null;
}

export function useProjectDeleteDialog({
  apiUrl,
  onDeleteSuccess,
  projectActions,
  projects,
  resetKey = null,
}: UseProjectDeleteDialogOptions) {
  const scope = useMemo(() => ({ apiUrl, resetKey }), [apiUrl, resetKey]);
  const [draft, setDraft] = useState<ProjectDeleteDraft | null>(null);
  const draftInScope = draft?.scope === scope ? draft : null;
  const draftProjectExists =
    !!draftInScope &&
    projects.some((project) => project.id === draftInScope.id);
  const pendingDeleteProject =
    draftInScope &&
    (draftProjectExists || projectActions.isDeletingProject(draftInScope.id))
      ? draftInScope
      : null;
  const latestDraftRef = useLatestRef(draft);
  const latestScopeRef = useLatestRef(scope);

  const closeDeleteDialog = useCallback(() => {
    setDraft((current) => (current?.scope === scope ? null : current));
  }, [scope]);

  const startDelete = useCallback(
    (project: ProjectActionTarget) => {
      setDraft({ id: project.id, name: project.name, scope });
    },
    [scope],
  );

  const confirmDelete = useCallback(() => {
    if (
      !pendingDeleteProject ||
      projectActions.isDeletingProject(pendingDeleteProject.id)
    ) {
      return;
    }

    const submittedDraft = pendingDeleteProject;
    const project: ProjectNavigationProject = {
      id: pendingDeleteProject.id,
      name: pendingDeleteProject.name,
    };
    void projectActions
      .deleteProject(project.id)
      .then(() => {
        if (
          latestScopeRef.current !== submittedDraft.scope ||
          latestDraftRef.current !== submittedDraft
        ) {
          return;
        }
        setDraft((current) => (current === submittedDraft ? null : current));
        toast.success("Project deleted", {
          description: "The project and its project threads were removed.",
        });
        onDeleteSuccess?.(project);
      })
      .catch((error) => {
        if (
          latestScopeRef.current !== submittedDraft.scope ||
          latestDraftRef.current !== submittedDraft
        ) {
          return;
        }
        const commandError = toDestructiveChatCommandError(
          error,
          "deleting this project",
        );
        logApiError("Failed to delete project", commandError);
        toast.error("Could not delete project", {
          description: commandError.message,
        });
      });
  }, [
    latestDraftRef,
    latestScopeRef,
    onDeleteSuccess,
    pendingDeleteProject,
    projectActions,
  ]);

  const deletePending = pendingDeleteProject
    ? projectActions.isDeletingProject(pendingDeleteProject.id)
    : false;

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
