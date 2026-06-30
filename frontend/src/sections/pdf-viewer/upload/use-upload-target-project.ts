import { useCallback } from "react";
import { toast } from "sonner";

import { useLatestRef } from "@/hooks/use-latest-ref";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { projectNameFromFileName } from "@/lib/projects";
import { uploadErrorMessage } from "./upload-document-messages";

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
  const visibleScopeRef = useLatestRef({ apiUrl, projectId });

  return useCallback(
    async (file: File): Promise<string | null> => {
      if (projectId) {
        return projectId;
      }

      const requestScope = { apiUrl, projectId };
      try {
        const desiredName = projectNameFromFileName(file.name);
        const project = await ensureProjectByName(desiredName, {
          apiUrl: requestScope.apiUrl,
          select: true,
        });
        const visibleScope = visibleScopeRef.current;
        if (
          visibleScope.apiUrl !== requestScope.apiUrl ||
          (visibleScope.projectId &&
            visibleScope.projectId !== requestScope.projectId &&
            visibleScope.projectId !== project.id)
        ) {
          return null;
        }
        return project.id;
      } catch (error) {
        logApiError("Failed to upload document", error);
        toast.error("Upload failed", {
          description: uploadErrorMessage(error),
        });
        return null;
      }
    },
    [apiUrl, ensureProjectByName, projectId, visibleScopeRef],
  );
}
