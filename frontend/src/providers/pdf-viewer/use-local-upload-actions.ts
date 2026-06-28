import { useCallback, type RefObject } from "react";
import { toast } from "sonner";

import {
  type DocumentRead,
  type ExtractionPipelineSettings,
  type ProjectRead,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  localUploadCanRetry,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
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
import { useEnsureUploadProject } from "./use-ensure-upload-project";
import { useUploadDocumentMutation } from "./use-upload-document-mutation";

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

interface UploadLocalDocumentOptions {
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
  const uploadDocumentMutation = useUploadDocumentMutation({
    apiUrl,
    extractionSettings,
  });
  const ensureUploadProject = useEnsureUploadProject({
    activateProject,
    apiUrl,
    createProject,
    docManagerRef,
    getAdapterGeneration,
    getCurrentProjectId,
    isAdapterGenerationCurrent,
    projectId,
    waitForDocumentManager,
  });

  const handleUploadSuccess = useCallback(
    (
      doc: DocumentRead,
      {
        file,
        generation,
        projectId: targetProjectId,
        viewerDocumentId,
      }: UploadLocalDocumentOptions,
    ) => {
      if (!isAdapterGenerationCurrent(generation)) {
        return;
      }
      const result = useWorkspaceStateStore
        .getState()
        .completeLocalUpload({
          viewerDocumentId,
          backendDocumentId: doc.id,
          fileName: file.name,
          projectId: targetProjectId,
        });
      syncViewerStoreRefs();
      if (!result.applied || !isAdapterGenerationCurrent(generation)) {
        return;
      }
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
    },
    [
      docManagerRef,
      isAdapterGenerationCurrent,
      setSelectedDocumentIds,
      syncViewerStoreRefs,
      viewerDocumentsRef,
    ],
  );

  const handleUploadError = useCallback(
    (
      error: Error,
      {
        failureToastDescription,
        file,
        generation,
        projectId: targetProjectId,
        viewerDocumentId,
      }: UploadLocalDocumentOptions,
    ) => {
      if (!isAdapterGenerationCurrent(generation)) {
        return;
      }
      const message = uploadErrorMessage(error);
      const result = useWorkspaceStateStore
        .getState()
        .failLocalUpload({
          viewerDocumentId,
          message,
          fileName: file.name,
          projectId: targetProjectId,
        });
      syncViewerStoreRefs();
      if (!result.applied || !isAdapterGenerationCurrent(generation)) {
        return;
      }
      logApiError("Failed to upload document", error);
      toast.error("Upload failed", {
        description: failureToastDescription(message),
      });
    },
    [isAdapterGenerationCurrent, syncViewerStoreRefs],
  );

  const uploadLocalDocument = useCallback(
    (options: UploadLocalDocumentOptions) => {
      void uploadDocumentMutation
        .mutateAsync({ file: options.file, projectId: options.projectId })
        .then((doc) => {
          handleUploadSuccess(doc, options);
        })
        .catch((error: Error) => {
          handleUploadError(error, options);
        });
    },
    [handleUploadError, handleUploadSuccess, uploadDocumentMutation],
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
      try {
        const nextOrder = [...docManager.getDocumentOrder(), tempId];
        useWorkspaceStateStore.getState().openLocalUploadDocument({
          viewerDocumentId: tempId,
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
        useWorkspaceStateStore.getState().failLocalUploadOpen({
          viewerDocumentId: tempId,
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

      const generation = getAdapterGeneration();
      const retryStarted = useWorkspaceStateStore
        .getState()
        .startLocalUploadRetry({
          viewerDocumentId,
          projectId: targetProjectId,
          fileName: file.name,
          file,
        });
      if (!retryStarted) {
        syncViewerStoreRefs();
        return;
      }
      syncViewerStoreRefs();
      uploadLocalDocument({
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
