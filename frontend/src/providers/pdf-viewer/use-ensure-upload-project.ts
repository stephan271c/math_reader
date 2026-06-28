import { useCallback, type RefObject } from "react";
import { toast } from "sonner";

import { isApiErrorCode } from "@/lib/api-errors";
import {
  getProjectByName,
  type ProjectRead,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { projectNameFromFileName } from "@/lib/projects";
import { uploadErrorMessage } from "./document-open-action-helpers";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";

interface UseEnsureUploadProjectOptions {
  activateProject: (project: ProjectRead) => void;
  apiUrl: string;
  createProject: (name: string) => Promise<ProjectRead>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  getAdapterGeneration: () => number;
  getCurrentProjectId: () => string;
  isAdapterGenerationCurrent: (generation: number) => boolean;
  projectId: string;
  waitForDocumentManager: () => Promise<DocumentManagerCapability | null>;
}

export function useEnsureUploadProject({
  activateProject,
  apiUrl,
  createProject,
  docManagerRef,
  getAdapterGeneration,
  getCurrentProjectId,
  isAdapterGenerationCurrent,
  projectId,
  waitForDocumentManager,
}: UseEnsureUploadProjectOptions) {
  return useCallback(
    async (file: File, generation: number): Promise<string | null> => {
      if (projectId) {
        return projectId;
      }

      let targetProject: ProjectRead;
      try {
        const desiredName = projectNameFromFileName(file.name);
        const existingProject = await getProjectByName(apiUrl, desiredName);
        if (!isAdapterGenerationCurrent(generation)) {
          return null;
        }
        if (existingProject) {
          targetProject = existingProject;
          activateProject(targetProject);
          docManagerRef.current = null;
        } else {
          try {
            targetProject = await createProject(desiredName);
            docManagerRef.current = null;
          } catch (error) {
            if (isApiErrorCode(error, "project_name_conflict")) {
              if (!isAdapterGenerationCurrent(generation)) {
                return null;
              }
              const conflictingProject = await getProjectByName(
                apiUrl,
                desiredName,
              );
              if (!isAdapterGenerationCurrent(generation)) {
                return null;
              }
              if (!conflictingProject) throw error;
              targetProject = conflictingProject;
              activateProject(targetProject);
              docManagerRef.current = null;
            } else {
              throw error;
            }
          }
        }
      } catch (error) {
        if (!isAdapterGenerationCurrent(generation)) {
          return null;
        }
        logApiError("Failed to upload document", error);
        toast.error("Upload failed", {
          description: uploadErrorMessage(error),
        });
        return null;
      }

      const docManager = await waitForDocumentManager();
      const nextGeneration = getAdapterGeneration();
      if (
        !docManager ||
        !isAdapterGenerationCurrent(nextGeneration) ||
        getCurrentProjectId() !== targetProject.id
      ) {
        if (!docManager) {
          toast.error("PDF viewer is still initializing.");
        }
        return null;
      }
      return targetProject.id;
    },
    [
      activateProject,
      apiUrl,
      createProject,
      docManagerRef,
      getAdapterGeneration,
      getCurrentProjectId,
      isAdapterGenerationCurrent,
      projectId,
      waitForDocumentManager,
    ],
  );
}
