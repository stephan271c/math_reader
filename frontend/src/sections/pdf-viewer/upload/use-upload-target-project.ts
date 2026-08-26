import { useCallback } from "react";
import type { ProjectRead } from "@/lib/api/backend";
import { projectNameFromFileName } from "@/lib/projects";

interface UseUploadTargetProjectOptions {
  ensureProjectByName: (
    name: string,
    options?: { select?: boolean },
  ) => Promise<ProjectRead>;
  projectId: string;
}

export function useUploadTargetProject({
  ensureProjectByName,
  projectId,
}: UseUploadTargetProjectOptions) {
  return useCallback(
    async (file: File): Promise<string | null> => {
      if (projectId) {
        return projectId;
      }

      const desiredName = projectNameFromFileName(file.name);
      const project = await ensureProjectByName(desiredName, {
        select: false,
      });
      return project.id;
    },
    [ensureProjectByName, projectId],
  );
}
