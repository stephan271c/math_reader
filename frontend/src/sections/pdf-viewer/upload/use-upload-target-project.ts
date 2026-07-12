import { useCallback } from "react";
import type { ProjectRead } from "@/lib/backend-api";
import { projectNameFromFileName } from "@/lib/projects";

interface UseUploadTargetProjectOptions {
  apiUrl: string;
  ensureProjectByName: (
    name: string,
    options?: { apiUrl?: string; select?: boolean },
  ) => Promise<ProjectRead>;
  projectId: string;
}

export function useUploadTargetProject({
  apiUrl,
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
        apiUrl,
        select: false,
      });
      return project.id;
    },
    [apiUrl, ensureProjectByName, projectId],
  );
}
