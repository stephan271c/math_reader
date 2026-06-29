import { useCallback, type RefObject } from "react";
import { toast } from "sonner";

import { isApiErrorCode } from "@/lib/api-errors";
import { getProjectByName, type ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { projectNameFromFileName } from "@/lib/projects";
import type { ProjectScopeSnapshot } from "@/providers/Project";
import { uploadErrorMessage } from "@/sections/pdf-viewer/upload/upload-document-messages";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";

interface UseEnsureUploadProjectOptions {
  activateProject: (project: ProjectRead) => void;
  createProjectWithoutActivation: (name: string) => Promise<ProjectRead>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  getCurrentProjectScope: () => ProjectScopeSnapshot;
  projectScope: ProjectScopeSnapshot;
  waitForDocumentManager: () => Promise<DocumentManagerCapability | null>;
}

export function useEnsureUploadProject({
  activateProject,
  createProjectWithoutActivation,
  docManagerRef,
  getCurrentProjectScope,
  projectScope,
  waitForDocumentManager,
}: UseEnsureUploadProjectOptions) {
  return useCallback(
    async (file: File): Promise<string | null> => {
      if (projectScope.projectId) {
        return projectScope.projectId;
      }

      const startingScope = projectScope;
      const scopesMatch = (
        currentScope: ProjectScopeSnapshot,
        expectedScope: ProjectScopeSnapshot,
      ) =>
        currentScope.apiUrl === expectedScope.apiUrl &&
        currentScope.projectId === expectedScope.projectId &&
        currentScope.selectionVersion === expectedScope.selectionVersion;
      const isUploadSetupCurrent = () => {
        return scopesMatch(getCurrentProjectScope(), startingScope);
      };
      let targetProject: ProjectRead;
      try {
        const desiredName = projectNameFromFileName(file.name);
        const existingProject = await getProjectByName(
          startingScope.apiUrl,
          desiredName,
        );
        if (!isUploadSetupCurrent()) {
          return null;
        }
        if (existingProject) {
          targetProject = existingProject;
        } else {
          try {
            targetProject = await createProjectWithoutActivation(desiredName);
            if (!isUploadSetupCurrent()) {
              return null;
            }
          } catch (error) {
            if (isApiErrorCode(error, "project_name_conflict")) {
              if (!isUploadSetupCurrent()) {
                return null;
              }
              const conflictingProject = await getProjectByName(
                startingScope.apiUrl,
                desiredName,
              );
              if (!isUploadSetupCurrent()) {
                return null;
              }
              if (!conflictingProject) throw error;
              targetProject = conflictingProject;
            } else {
              throw error;
            }
          }
        }
      } catch (error) {
        if (!isUploadSetupCurrent()) {
          return null;
        }
        logApiError("Failed to upload document", error);
        toast.error("Upload failed", {
          description: uploadErrorMessage(error),
        });
        return null;
      }

      if (!isUploadSetupCurrent()) {
        return null;
      }
      activateProject(targetProject);
      const postActivationScope = getCurrentProjectScope();
      docManagerRef.current = null;

      const docManager = await waitForDocumentManager();
      const currentScope = getCurrentProjectScope();
      if (
        !docManager ||
        !scopesMatch(currentScope, postActivationScope)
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
      createProjectWithoutActivation,
      docManagerRef,
      getCurrentProjectScope,
      projectScope,
      waitForDocumentManager,
    ],
  );
}
