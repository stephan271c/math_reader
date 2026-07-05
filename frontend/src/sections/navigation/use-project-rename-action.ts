"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import type { ProjectActions } from "@/hooks/use-project-actions";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { useProjectActionRequestToken } from "@/sections/navigation/use-project-action-request-token";
import { projectRenameSubmission } from "@/sections/navigation/project-rename-policy";

type ProjectActionTarget = Pick<ProjectRead, "id" | "name">;

interface UseProjectRenameActionOptions {
  apiUrl: string;
  projectActions: Pick<
    ProjectActions,
    "isRenamingProject" | "renameProject"
  >;
  projects: readonly ProjectActionTarget[];
  resetKey?: string | null;
}

export function useProjectRenameAction({
  apiUrl,
  projectActions,
  projects,
  resetKey = null,
}: UseProjectRenameActionOptions) {
  const [renamingProjectId, setRenamingProjectId] = useState<string | null>(
    null,
  );
  const [renameName, setRenameName] = useState("");
  const {
    begin: beginRenameRequest,
    clear: clearRenameRequest,
    hasCurrent: hasRenameRequest,
    isCurrent: isCurrentRenameRequest,
    pending: renameRequestPending,
  } = useProjectActionRequestToken();

  const cancelRename = useCallback(() => {
    clearRenameRequest();
    setRenamingProjectId(null);
    setRenameName("");
  }, [clearRenameRequest]);

  useEffect(() => {
    cancelRename();
  }, [apiUrl, cancelRename, resetKey]);

  useEffect(() => {
    const projectIds = new Set(projects.map((project) => project.id));
    if (
      renamingProjectId &&
      !renameRequestPending &&
      !projectIds.has(renamingProjectId)
    ) {
      setRenamingProjectId(null);
      setRenameName("");
    }
  }, [projects, renameRequestPending, renamingProjectId]);

  const startRename = useCallback(
    (project: ProjectActionTarget) => {
      clearRenameRequest();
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
        hasRenameRequest()
      ) {
        return;
      }

      const submission = projectRenameSubmission(renameName, project.name);
      if (submission.kind === "cancel") {
        cancelRename();
        return;
      }

      const action = beginRenameRequest({ apiUrl, projectId: project.id });
      void projectActions
        .renameProject(project.id, submission.name)
        .then(() => {
          if (!isCurrentRenameRequest(action)) {
            return;
          }
          clearRenameRequest();
          setRenamingProjectId(null);
          setRenameName("");
        })
        .catch((error) => {
          if (!isCurrentRenameRequest(action)) {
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
      beginRenameRequest,
      cancelRename,
      clearRenameRequest,
      hasRenameRequest,
      isCurrentRenameRequest,
      projectActions,
      renameName,
      renamingProjectId,
    ],
  );

  const renamePending =
    projectActions.isRenamingProject || renameRequestPending;

  return useMemo(
    () => ({
      cancelRename,
      renameName,
      renamePending,
      renamingProjectId,
      setRenameName,
      startRename,
      submitRename,
    }),
    [
      cancelRename,
      renameName,
      renamePending,
      renamingProjectId,
      startRename,
      submitRename,
    ],
  );
}
