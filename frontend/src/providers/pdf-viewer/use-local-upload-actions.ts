import { useCallback, type RefObject } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import { isApiErrorCode } from "@/lib/api-errors";
import {
  getProjectByName,
  uploadProjectDocument,
  type DocumentRead,
  type ExtractionPipelineSettings,
  type ProjectRead,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  localUploadCanRetry,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { projectNameFromFileName } from "@/lib/projects";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  isPdfFile,
  LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE,
  pdfOpenErrorMessage,
  resolvedDocumentOrder,
  showUploadFinishedToast,
  syncFromManagerSafely,
  uploadErrorMessage,
} from "./document-open-action-helpers";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "./embedpdf-capabilities";

interface UseLocalUploadActionsOptions {
  apiUrl: string;
  activateProject: (project: ProjectRead) => void;
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  createProject: (name: string) => Promise<ProjectRead>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  extractionSettings: ExtractionPipelineSettings;
  getAdapterGeneration: () => number;
  getCurrentProjectId: () => string;
  isAdapterGenerationCurrent: (generation: number) => boolean;
  projectId: string;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  syncFromManager: () => void;
  syncViewerStoreRefs: () => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  waitForDocumentManager: () => Promise<DocumentManagerCapability | null>;
}

interface UploadLocalDocumentVariables {
  attemptId: string;
  failureToastDescription: (message: string) => string;
  file: File;
  generation: number;
  projectId: string;
  viewerDocumentId: string;
}

export function useLocalUploadActions({
  apiUrl,
  activateProject,
  bufferCacheRef,
  createProject,
  docManagerRef,
  extractionSettings,
  getAdapterGeneration,
  getCurrentProjectId,
  isAdapterGenerationCurrent,
  projectId,
  setSelectedDocumentIds,
  syncFromManager,
  syncViewerStoreRefs,
  viewerDocumentsRef,
  waitForDocumentManager,
}: UseLocalUploadActionsOptions) {
  const queryClient = useQueryClient();
  const uploadDocumentMutation = useMutation<
    DocumentRead,
    Error,
    UploadLocalDocumentVariables
  >({
    mutationFn: ({ file, projectId: targetProjectId }) =>
      uploadProjectDocument(
        apiUrl,
        targetProjectId,
        file,
        file.name,
        extractionSettings,
      ),
  });

  const invalidateProjectDocuments = useCallback(
    (targetProjectId: string) => {
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.projectDocuments(apiUrl, targetProjectId),
      });
    },
    [apiUrl, queryClient],
  );

  const uploadLocalDocument = useCallback(
    (options: UploadLocalDocumentVariables) => {
      const {
        attemptId,
        failureToastDescription,
        file,
        generation,
        projectId: targetProjectId,
        viewerDocumentId,
      } = options;
      void (async () => {
        try {
          const doc = await uploadDocumentMutation.mutateAsync(options);
          if (!isAdapterGenerationCurrent(generation)) {
            return;
          }
          const result = useWorkspaceStateStore
            .getState()
            .completeLocalUploadAttempt({
              viewerDocumentId,
              attemptId,
              backendDocumentId: doc.id,
              fileName: file.name,
              projectId: targetProjectId,
            });
          syncViewerStoreRefs();
          if (!result.applied || !isAdapterGenerationCurrent(generation)) {
            return;
          }
          invalidateProjectDocuments(targetProjectId);
          const docManager = docManagerRef.current;
          if (docManager) {
            setSelectedDocumentIds(
              resolvedDocumentOrder(
                docManager.getDocumentOrder(),
                viewerDocumentsRef.current,
                { [viewerDocumentId]: doc.id },
              ),
            );
          }
          showUploadFinishedToast(file.name, doc);
        } catch (error) {
          if (!isAdapterGenerationCurrent(generation)) {
            return;
          }
          const message = uploadErrorMessage(error);
          const result = useWorkspaceStateStore
            .getState()
            .failLocalUploadAttempt({
              viewerDocumentId,
              attemptId,
              message,
              fileName: file.name,
              projectId: targetProjectId,
            });
          syncViewerStoreRefs();
          if (!result.applied || !isAdapterGenerationCurrent(generation)) {
            return;
          }
          logApiError("Failed to upload document", error);
          invalidateProjectDocuments(targetProjectId);
          toast.error("Upload failed", {
            description: failureToastDescription(message),
          });
        }
      })();
    },
    [
      docManagerRef,
      invalidateProjectDocuments,
      isAdapterGenerationCurrent,
      setSelectedDocumentIds,
      syncViewerStoreRefs,
      uploadDocumentMutation,
      viewerDocumentsRef,
    ],
  );

  const ensureUploadProject = useCallback(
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

  const openLocalDocument = useCallback(
    async (file: File): Promise<void> => {
      if (!isPdfFile(file)) {
        toast.error("Only PDF files are supported.");
        return;
      }

      let generation = getAdapterGeneration();
      let docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }

      const targetProjectId = await ensureUploadProject(file, generation);
      if (!targetProjectId) {
        return;
      }
      if (!projectId) {
        generation = getAdapterGeneration();
        docManager = docManagerRef.current;
        if (!docManager || !isAdapterGenerationCurrent(generation)) {
          toast.error("PDF viewer is still initializing.");
          return;
        }
      }

      const tempId = crypto.randomUUID();
      const attemptId = crypto.randomUUID();

      try {
        const nextOrder = [...docManager.getDocumentOrder(), tempId];
        useWorkspaceStateStore.getState().openLocalUploadDocument({
          viewerDocumentId: tempId,
          attemptId,
          projectId: targetProjectId,
          fileName: file.name,
          file,
          openDocumentIds: nextOrder,
        });
        syncViewerStoreRefs();
        setSelectedDocumentIds(
          resolvedDocumentOrder(nextOrder, viewerDocumentsRef.current),
        );

        const buffer = await file.arrayBuffer();
        if (!isAdapterGenerationCurrent(generation)) {
          return;
        }
        bufferCacheRef.current.set(tempId, buffer);

        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: file.name,
            documentId: tempId,
            autoActivate: true,
          }),
        );

        if (!isAdapterGenerationCurrent(generation)) {
          return;
        }
        syncFromManagerSafely(syncFromManager);
        uploadLocalDocument({
          attemptId,
          failureToastDescription: (message) =>
            `The PDF is viewable locally, but backend upload failed. ${message}`,
          file,
          generation,
          projectId: targetProjectId,
          viewerDocumentId: tempId,
        });
      } catch (error) {
        if (!isAdapterGenerationCurrent(generation)) {
          return;
        }
        const message = pdfOpenErrorMessage(error);
        syncFromManagerSafely(syncFromManager);
        useWorkspaceStateStore.getState().failLocalUploadOpenAttempt({
          viewerDocumentId: tempId,
          attemptId,
          message,
          fileName: file.name,
          projectId: targetProjectId,
        });
        syncViewerStoreRefs();
        toast.error("Failed to open PDF", { description: message });
      }
    },
    [
      bufferCacheRef,
      docManagerRef,
      ensureUploadProject,
      getAdapterGeneration,
      isAdapterGenerationCurrent,
      projectId,
      setSelectedDocumentIds,
      syncFromManager,
      syncViewerStoreRefs,
      uploadLocalDocument,
      viewerDocumentsRef,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const draft =
        useWorkspaceStateStore.getState().localUploadsById[viewerDocumentId];
      const document = viewerDocumentsRef.current[viewerDocumentId];
      if (!draft || !localUploadCanRetry(document)) {
        return;
      }
      const file = draft.file;
      const targetProjectId = getCurrentProjectId();
      if (!targetProjectId) {
        useWorkspaceStateStore.getState().markLocalUploadRetryUnavailable(
          viewerDocumentId,
          LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE,
        );
        syncViewerStoreRefs();
        toast.error("Upload retry unavailable", {
          description: LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE,
        });
        return;
      }

      const attemptId = crypto.randomUUID();
      const generation = getAdapterGeneration();
      useWorkspaceStateStore.getState().startLocalUploadRetry({
        viewerDocumentId,
        attemptId,
        projectId: targetProjectId,
        fileName: file.name,
        file,
      });
      syncViewerStoreRefs();
      uploadLocalDocument({
        attemptId,
        failureToastDescription: (message) => message,
        file,
        generation,
        projectId: targetProjectId,
        viewerDocumentId,
      });
    },
    [
      getAdapterGeneration,
      getCurrentProjectId,
      syncViewerStoreRefs,
      uploadLocalDocument,
      viewerDocumentsRef,
    ],
  );

  return { openLocalDocument, retryUpload };
}
