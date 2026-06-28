import {
  useCallback,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import { isApiErrorCode } from "@/lib/api-errors";
import {
  getProjectByName,
  uploadProjectDocument,
  type ExtractionPipelineSettings,
  type ProjectRead,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  applyLocalUploadSynced,
  applyViewerDocumentOrder,
  createLocalUploadViewerDocumentSnapshot,
  localUploadCanRetry,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { projectNameFromFileName } from "@/lib/projects";
import {
  useWorkspaceStateStore,
  type LocalUploadDraft,
} from "@/lib/workspace-state-store";
import {
  isCurrentUploadAttempt,
  isPdfFile,
  LOCAL_UPLOAD_RETRY_MISSING_FILE_MESSAGE,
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
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  setLocalUploadStatus: (
    tempId: string,
    patch: Partial<Omit<LocalUploadDraft, "tempId">>,
  ) => void;
  setLocalUploadStatusForAttempt: (
    tempId: string,
    attemptId: string,
    patch: Partial<Omit<LocalUploadDraft, "tempId" | "attemptId" | "file">>,
  ) => boolean;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  syncFromManager: () => void;
  upsertLocalUpload: (draft: LocalUploadDraft) => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  waitForDocumentManager: () => Promise<DocumentManagerCapability | null>;
}

function isCurrentDraftAttempt(
  viewerDocumentId: string,
  attemptId: string,
): boolean {
  return (
    useWorkspaceStateStore.getState().localUploadsById[viewerDocumentId]
      ?.attemptId === attemptId
  );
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
  refreshProjectDocuments,
  setLocalUploadStatus,
  setLocalUploadStatusForAttempt,
  setSelectedDocumentIds,
  setViewerState,
  syncFromManager,
  upsertLocalUpload,
  viewerDocumentsRef,
  waitForDocumentManager,
}: UseLocalUploadActionsOptions) {
  const uploadLocalDocument = useCallback(
    (options: {
      attemptId: string;
      failureToastDescription: (message: string) => string;
      file: File;
      generation: number;
      projectId: string;
      viewerDocumentId: string;
    }) => {
      const {
        attemptId,
        failureToastDescription,
        file,
        generation,
        projectId: targetProjectId,
        viewerDocumentId,
      } = options;

      setViewerState((current) => {
        if (!current.documents[viewerDocumentId]) {
          return current;
        }
        return applyLocalUploadStarted(
          current,
          viewerDocumentId,
          file.name,
          attemptId,
        );
      });
      setLocalUploadStatus(viewerDocumentId, {
        attemptId,
        error: undefined,
        file,
        fileName: file.name,
        projectId: targetProjectId,
        status: "uploading",
      });

      void uploadProjectDocument(
        apiUrl,
        targetProjectId,
        file,
        file.name,
        extractionSettings,
      )
        .then((doc) => {
          if (
            !isAdapterGenerationCurrent(generation) ||
            !isCurrentDraftAttempt(viewerDocumentId, attemptId)
          ) {
            return;
          }
          let viewerApplied = false;
          setViewerState((current) => {
            if (
              !isCurrentUploadAttempt(
                current.documents[viewerDocumentId],
                attemptId,
              )
            ) {
              return current;
            }
            viewerApplied = true;
            return applyLocalUploadSynced(
              current,
              viewerDocumentId,
              doc.id,
              file.name,
            );
          });
          if (
            !viewerApplied ||
            !isAdapterGenerationCurrent(generation) ||
            !isCurrentDraftAttempt(viewerDocumentId, attemptId)
          ) {
            return;
          }
          const draftApplied = setLocalUploadStatusForAttempt(
            viewerDocumentId,
            attemptId,
            {
              backendDocumentId: doc.id,
              error: undefined,
              fileName: file.name,
              projectId: targetProjectId,
              status: "synced",
            },
          );
          if (!draftApplied || !isAdapterGenerationCurrent(generation)) {
            return;
          }
          refreshProjectDocuments(targetProjectId);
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
        })
        .catch((error) => {
          if (
            !isAdapterGenerationCurrent(generation) ||
            !isCurrentDraftAttempt(viewerDocumentId, attemptId)
          ) {
            return;
          }
          const message = uploadErrorMessage(error);
          let viewerApplied = false;
          setViewerState((current) => {
            if (
              !isCurrentUploadAttempt(
                current.documents[viewerDocumentId],
                attemptId,
              )
            ) {
              return current;
            }
            viewerApplied = true;
            return applyLocalUploadFailed(
              current,
              viewerDocumentId,
              message,
              file.name,
            );
          });
          if (
            !viewerApplied ||
            !isAdapterGenerationCurrent(generation) ||
            !isCurrentDraftAttempt(viewerDocumentId, attemptId)
          ) {
            return;
          }
          const draftApplied = setLocalUploadStatusForAttempt(
            viewerDocumentId,
            attemptId,
            {
              error: message,
              fileName: file.name,
              projectId: targetProjectId,
              status: "error",
            },
          );
          if (!draftApplied || !isAdapterGenerationCurrent(generation)) {
            return;
          }
          logApiError("Failed to upload document", error);
          refreshProjectDocuments(targetProjectId);
          toast.error("Upload failed", {
            description: failureToastDescription(message),
          });
        });
    },
    [
      apiUrl,
      docManagerRef,
      extractionSettings,
      isAdapterGenerationCurrent,
      refreshProjectDocuments,
      setLocalUploadStatus,
      setLocalUploadStatusForAttempt,
      setSelectedDocumentIds,
      setViewerState,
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
        const buffer = await file.arrayBuffer();
        if (!isAdapterGenerationCurrent(generation)) {
          return;
        }
        bufferCacheRef.current.set(tempId, buffer);
        upsertLocalUpload({
          tempId,
          attemptId,
          projectId: targetProjectId,
          fileName: file.name,
          file,
          status: "uploading",
        });

        const nextOrder = [...docManager.getDocumentOrder(), tempId];
        setViewerState((current) =>
          upsertViewerDocument(
            applyViewerDocumentOrder(current, nextOrder),
            createLocalUploadViewerDocumentSnapshot({
              viewerId: tempId,
              name: file.name,
              status: "loading",
              error: null,
              upload: { status: "uploading", attemptId },
            }),
          ),
        );
        setSelectedDocumentIds(
          resolvedDocumentOrder(nextOrder, viewerDocumentsRef.current),
        );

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
        upsertLocalUpload({
          tempId,
          attemptId,
          projectId: targetProjectId,
          fileName: file.name,
          file,
          status: "error",
          error: message,
        });
        setViewerState((current) =>
          upsertViewerDocument(
            current,
            createLocalUploadViewerDocumentSnapshot({
              viewerId: tempId,
              name: file.name,
              status: "error",
              error: message,
              upload: { status: "error", message },
            }),
          ),
        );
        syncFromManagerSafely(syncFromManager);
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
      setViewerState,
      syncFromManager,
      upsertLocalUpload,
      uploadLocalDocument,
      viewerDocumentsRef,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const draft =
        useWorkspaceStateStore.getState().localUploadsById[viewerDocumentId];
      const document = viewerDocumentsRef.current[viewerDocumentId];
      if (
        !draft ||
        !localUploadCanRetry(document) ||
        draft.status !== "error"
      ) {
        return;
      }
      const file = draft.file;
      if (!file) {
        setLocalUploadStatus(viewerDocumentId, {
          error: LOCAL_UPLOAD_RETRY_MISSING_FILE_MESSAGE,
          status: "error",
        });
        setViewerState((current) =>
          applyLocalUploadFailed(
            current,
            viewerDocumentId,
            LOCAL_UPLOAD_RETRY_MISSING_FILE_MESSAGE,
          ),
        );
        toast.error("Upload retry unavailable", {
          description: LOCAL_UPLOAD_RETRY_MISSING_FILE_MESSAGE,
        });
        return;
      }

      const targetProjectId = getCurrentProjectId();
      if (!targetProjectId) {
        setLocalUploadStatus(viewerDocumentId, {
          error: LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE,
          status: "error",
        });
        setViewerState((current) =>
          applyLocalUploadFailed(
            current,
            viewerDocumentId,
            LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE,
          ),
        );
        toast.error("Upload retry unavailable", {
          description: LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE,
        });
        return;
      }

      const attemptId = crypto.randomUUID();
      const generation = getAdapterGeneration();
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
      setLocalUploadStatus,
      setViewerState,
      uploadLocalDocument,
      viewerDocumentsRef,
    ],
  );

  return { openLocalDocument, retryUpload };
}
