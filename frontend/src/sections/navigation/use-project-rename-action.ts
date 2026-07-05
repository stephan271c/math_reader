"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";

import type { ProjectActions } from "@/hooks/use-project-actions";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { projectRenameSubmission } from "@/sections/navigation/project-rename-policy";

type ProjectActionTarget = Pick<ProjectRead, "id" | "name">;

interface ProjectActionRequest {
  apiUrl: string;
  projectId: string;
}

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
  const [renameRequest, setRenameRequest] =
    useState<ProjectActionRequest | null>(null);
  const renameRequestRef = useRef<ProjectActionRequest | null>(null);

  const clearRenameRequest = useCallback(() => {
    renameRequestRef.current = null;
    setRenameRequest(null);
  }, []);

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
      !renameRequest &&
      !projectIds.has(renamingProjectId)
    ) {
      setRenamingProjectId(null);
      setRenameName("");
    }
  }, [projects, renameRequest, renamingProjectId]);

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
        renameRequestRef.current
      ) {
        return;
      }

      const submission = projectRenameSubmission(renameName, project.name);
      if (submission.kind === "cancel") {
        cancelRename();
        return;
      }

      const action = { apiUrl, projectId: project.id };
      renameRequestRef.current = action;
      setRenameRequest(action);
      void projectActions
        .renameProject(project.id, submission.name)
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

  const renamePending =
    projectActions.isRenamingProject || renameRequest !== null;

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
