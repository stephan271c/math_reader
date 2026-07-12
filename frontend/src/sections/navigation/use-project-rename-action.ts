"use client";

import { useCallback, useMemo, useState } from "react";
import { toast } from "sonner";

import type { ProjectActions } from "@/hooks/use-project-actions";
import { useLatestRef } from "@/hooks/use-latest-ref";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { projectRenameSubmission } from "@/sections/navigation/project-rename-policy";

type ProjectActionTarget = Pick<ProjectRead, "id" | "name">;

type ProjectRenameDraft = {
  name: string;
  projectId: string;
  scope: object;
};

interface UseProjectRenameActionOptions {
  apiUrl: string;
  projectActions: Pick<ProjectActions, "isRenamingProject" | "renameProject">;
  projects: readonly ProjectActionTarget[];
  resetKey?: string | null;
}

export function useProjectRenameAction({
  apiUrl,
  projectActions,
  projects,
  resetKey = null,
}: UseProjectRenameActionOptions) {
  const scope = useMemo(() => ({ apiUrl, resetKey }), [apiUrl, resetKey]);
  const [draft, setDraft] = useState<ProjectRenameDraft | null>(null);
  const draftInScope = draft?.scope === scope ? draft : null;
  const draftProjectExists =
    !!draftInScope &&
    projects.some((project) => project.id === draftInScope.projectId);
  const visibleDraft =
    draftInScope &&
    (draftProjectExists ||
      projectActions.isRenamingProject(draftInScope.projectId))
      ? draftInScope
      : null;
  const latestDraftRef = useLatestRef(draft);
  const latestScopeRef = useLatestRef(scope);

  const cancelRename = useCallback(() => {
    setDraft((current) => (current?.scope === scope ? null : current));
  }, [scope]);

  const startRename = useCallback(
    (project: ProjectActionTarget) => {
      setDraft({
        name: project.name,
        projectId: project.id,
        scope,
      });
    },
    [scope],
  );

  const submitRename = useCallback(
    (project: ProjectActionTarget) => {
      if (
        visibleDraft?.projectId !== project.id ||
        projectActions.isRenamingProject(project.id)
      ) {
        return;
      }

      const submission = projectRenameSubmission(
        visibleDraft.name,
        project.name,
      );
      if (submission.kind === "cancel") {
        cancelRename();
        return;
      }

      const submittedDraft = visibleDraft;
      void projectActions
        .renameProject(project.id, submission.name)
        .then(() => {
          setDraft((current) => (current === submittedDraft ? null : current));
        })
        .catch((error) => {
          if (
            latestScopeRef.current !== submittedDraft.scope ||
            latestDraftRef.current !== submittedDraft
          ) {
            return;
          }
          logApiError("Failed to rename project", error);
          const message =
            error instanceof Error ? error.message : "Project rename failed.";
          toast.error("Could not rename project", {
            description: message,
          });
        });
    },
    [
      cancelRename,
      latestDraftRef,
      latestScopeRef,
      projectActions,
      visibleDraft,
    ],
  );

  const isRenamePending = useCallback(
    (projectId: string) => projectActions.isRenamingProject(projectId),
    [projectActions],
  );
  const renamePending = visibleDraft
    ? isRenamePending(visibleDraft.projectId)
    : false;

  return useMemo(
    () => ({
      cancelRename,
      isRenamePending,
      renameName: visibleDraft?.name ?? "",
      renamePending,
      renamingProjectId: visibleDraft?.projectId ?? null,
      setRenameName: (name: string) =>
        setDraft((current) =>
          current?.scope === scope ? { ...current, name } : current,
        ),
      startRename,
      submitRename,
    }),
    [
      cancelRename,
      isRenamePending,
      renamePending,
      scope,
      startRename,
      submitRename,
      visibleDraft,
    ],
  );
}
