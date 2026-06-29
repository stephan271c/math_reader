import { useCallback } from "react";
import { toast } from "sonner";

import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { projectNameFromFileName } from "@/lib/projects";
import { uploadErrorMessage } from "./upload-document-messages";

interface UseUploadTargetProjectOptions {
  apiUrl: string;
  ensureProjectByName: (
    name: string,
    options?: { apiUrl?: string; select?: boolean },
  ) => Promise<ProjectRead | null>;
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

      try {
        const desiredName = projectNameFromFileName(file.name);
        const project = await ensureProjectByName(desiredName, {
          apiUrl,
          select: true,
        });
        return project?.id ?? null;
      } catch (error) {
        logApiError("Failed to upload document", error);
        toast.error("Upload failed", {
          description: uploadErrorMessage(error),
        });
        return null;
      }
    },
    [apiUrl, ensureProjectByName, projectId],
  );
}
