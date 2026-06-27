import {
  useCallback,
  type Dispatch,
  type SetStateAction,
  type RefObject,
} from "react";
import { flushSync } from "react-dom";
import { toast } from "sonner";

import { isApiErrorCode } from "@/lib/api-errors";
import {
  getDocumentPdfBuffer,
  getProjectByName,
  uploadProjectDocument,
  type DocumentRead,
  type ExtractionPipelineSettings,
  type ProjectRead,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  applyViewerActiveDocument,
  applyViewerDocumentOrder,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  localUploadCanRetry,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  planLocalUploadFailedCompletion,
  planLocalUploadSyncedCompletion,
  type LocalUploadCompletionCommand,
  type LocalUploadCompletionPlan,
} from "@/lib/pdf-viewer-transition-planning";
import { projectNameFromFileName } from "@/lib/projects";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "./embedpdf-capabilities";
import type { BackendDocumentOpenResult } from "./backend-document-open";
import type { ChatAnchorRefreshOptions, OpenDocumentOptions } from "./types";
import type { ProjectOwnershipToken } from "../project-transition";

interface UseDocumentOpenActionsOptions {
  apiUrl: string;
  activateProject: (project: ProjectRead) => void;
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  createProject: (name: string) => Promise<ProjectRead>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  extractionSettings: ExtractionPipelineSettings;
  fileCacheRef: RefObject<Map<string, File>>;
  getProjectOwnershipToken: () => ProjectOwnershipToken;
  isProjectOwnershipTokenCurrent: (token: ProjectOwnershipToken) => boolean;
  openingRef: RefObject<Set<string>>;
  refreshBackendDocumentChatAnchors: (
    backendDocumentId: string,
    options?: ChatAnchorRefreshOptions,
  ) => Promise<void>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  syncFromManager: () => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  viewerStateRef: RefObject<ViewerState>;
  waitForDocumentManager: () => Promise<DocumentManagerCapability | null>;
}

export function uploadFinishedToastForDocument(
  fileName: string,
  document: { status?: string | null },
): { description: string; level: "success" | "warning"; title: string } {
  switch (document.status) {
    case "failed":
      return {
        level: "warning",
        title: "PDF saved, OCR could not be queued",
        description: `${fileName} is synced to the project. Retry OCR from the document list.`,
      };
    case "statement_failed":
      return {
        level: "warning",
        title: "PDF saved, statement extraction failed",
        description: `${fileName} is synced to the project. Resume or restart extraction from the document list.`,
      };
    case "indexing_failed":
      return {
        level: "warning",
        title: "PDF saved, indexing failed",
        description: `${fileName} is synced to the project, but indexing did not finish.`,
      };
    case "uploaded":
    case "ocr_pending":
    case "statements_pending":
    case "indexing_pending":
    case "chunks_pending":
    case "ocr_ready":
    case "statements_ready":
    case "indexed":
    default:
      return {
        level: "success",
        title: "Upload complete",
        description: `${fileName} is now synced to the project.`,
      };
  }
}

function showUploadFinishedToast(fileName: string, document: DocumentRead) {
  const uploadToast = uploadFinishedToastForDocument(fileName, document);
  if (uploadToast.level === "warning") {
    toast.warning(uploadToast.title, {
      description: uploadToast.description,
    });
    return;
  }

  toast.success(uploadToast.title, {
    description: uploadToast.description,
  });
}

function pdfOpenErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Unable to open the PDF.";
}

function syncFromManagerSafely(syncFromManager: () => void): void {
  try {
    syncFromManager();
  } catch (error) {
    logApiError("Failed to sync PDF viewer state", error);
  }
}

function resolvedDocumentOrder(
  documentOrder: string[],
  viewerDocuments: ViewerState["documents"],
  overrides: Record<string, string> = {},
): string[] {
  return documentOrder.map(
    (viewerId) =>
      overrides[viewerId] ??
      projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
        { documents: viewerDocuments },
        viewerId,
      ),
  );
}

function commitLocalUploadCompletion({
  planCompletion,
  setViewerState,
}: {
  planCompletion: (current: ViewerState) => LocalUploadCompletionPlan;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
}): LocalUploadCompletionCommand | null {
  let command: LocalUploadCompletionCommand | null = null;
  flushSync(() => {
    setViewerState((current) => {
      const plan = planCompletion(current);
      command = plan.command;
      return plan.nextState;
    });
  });
  return command;
}

const LOCAL_UPLOAD_RETRY_MISSING_FILE_MESSAGE =
  "The original file is no longer available. Re-upload the PDF.";
const LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE =
  "No active project is available. Select a project, then retry upload.";

function reportLocalUploadRetryPreconditionFailure({
  message,
  setViewerState,
  viewerDocumentId,
}: {
  message: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
}): boolean {
  let applied = false;
  flushSync(() => {
    setViewerState((current) => {
      if (!localUploadCanRetry(current.documents[viewerDocumentId])) {
        return current;
      }
      applied = true;
      return applyLocalUploadFailed(current, viewerDocumentId, message);
    });
  });

  if (applied) {
    toast.error("Upload retry unavailable", { description: message });
  }
  return applied;
}

export function useDocumentOpenActions({
  apiUrl,
  activateProject,
  bufferCacheRef,
  createProject,
  docManagerRef,
  extractionSettings,
  fileCacheRef,
  getProjectOwnershipToken,
  isProjectOwnershipTokenCurrent,
  openingRef,
  refreshBackendDocumentChatAnchors,
  refreshProjectDocuments,
  setSelectedDocumentIds,
  setViewerState,
  syncFromManager,
  viewerDocumentsRef,
  viewerStateRef,
  waitForDocumentManager,
}: UseDocumentOpenActionsOptions) {
  const openBackendDocument = useCallback(
    async (
      document: DocumentRead,
      options: OpenDocumentOptions = {},
    ): Promise<BackendDocumentOpenResult> => {
      const projectOwnershipToken = getProjectOwnershipToken();
      const isCurrent = () =>
        isProjectOwnershipTokenCurrent(projectOwnershipToken);
      const staleProjectResult = (): BackendDocumentOpenResult => ({
        ok: false,
        reason: "stale-project",
        message: "Document open was cancelled because the project changed.",
      });
      const autoActivate = options.autoActivate ?? true;
      const docManager = docManagerRef.current;
      if (!isCurrent()) {
        return staleProjectResult();
      }
      if (!docManager) {
        return {
          ok: false,
          reason: "viewer-unavailable",
          message: "PDF viewer is still initializing.",
        };
      }
      if (docManager.isDocumentOpen(document.id)) {
        if (autoActivate) {
          docManager.setActiveDocument(document.id);
        }
        syncFromManagerSafely(syncFromManager);
        return {
          ok: true,
          status: "already-open",
          viewerDocumentId: document.id,
        };
      }
      if (openingRef.current.has(document.id)) {
        return {
          ok: false,
          reason: "open-in-progress",
          message: "Document is already opening.",
        };
      }

      openingRef.current.add(document.id);
      try {
        const nextOrder = [...docManager.getDocumentOrder(), document.id];
        setViewerState((current) =>
          upsertViewerDocument(
            applyViewerDocumentOrder(current, nextOrder),
            createProjectViewerDocumentSnapshot({
              id: document.id,
              name: document.title,
              status: "loading",
              error: null,
            }),
          ),
        );
        setSelectedDocumentIds(
          resolvedDocumentOrder(nextOrder, viewerDocumentsRef.current),
        );

        let buffer: ArrayBuffer;
        try {
          buffer = await getDocumentPdfBuffer(document.id, apiUrl);
          if (!isCurrent()) {
            return staleProjectResult();
          }
        } catch (error) {
          if (!isCurrent()) {
            return staleProjectResult();
          }
          logApiError("Failed to fetch PDF", error);
          const message = pdfOpenErrorMessage(error);
          setViewerState((current) =>
            upsertViewerDocument(
              current,
              createProjectViewerDocumentSnapshot({
                id: document.id,
                name: document.title,
                status: "error",
                error: message,
              }),
            ),
          );
          syncFromManagerSafely(syncFromManager);
          return { ok: false, reason: "pdf-fetch-failed", message };
        }

        try {
          await taskToPromise(
            docManager.openDocumentBuffer({
              buffer,
              name: document.title,
              documentId: document.id,
              autoActivate,
            }),
          );
        } catch (error) {
          if (!isCurrent()) {
            return staleProjectResult();
          }
          logApiError("Failed to open PDF", error);
          const message = pdfOpenErrorMessage(error);
          setViewerState((current) =>
            upsertViewerDocument(
              current,
              createProjectViewerDocumentSnapshot({
                id: document.id,
                name: document.title,
                status: "error",
                error: message,
              }),
            ),
          );
          syncFromManagerSafely(syncFromManager);
          return { ok: false, reason: "viewer-open-failed", message };
        }

        if (!isCurrent()) {
          return staleProjectResult();
        }
        syncFromManagerSafely(syncFromManager);
        try {
          await refreshBackendDocumentChatAnchors(document.id, { isCurrent });
        } catch (error) {
          if (!isCurrent()) {
            return staleProjectResult();
          }
          logApiError("Failed to refresh backend document chat anchors", error);
        }
        if (!isCurrent()) {
          return staleProjectResult();
        }
        return {
          ok: true,
          status: "opened",
          viewerDocumentId: document.id,
        };
      } finally {
        openingRef.current.delete(document.id);
      }
    },
    [
      apiUrl,
      docManagerRef,
      getProjectOwnershipToken,
      isProjectOwnershipTokenCurrent,
      openingRef,
      refreshBackendDocumentChatAnchors,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
      viewerDocumentsRef,
    ],
  );

  const openDocument = useCallback(
    async (document: DocumentRead, options: OpenDocumentOptions = {}) => {
      const result = await openBackendDocument(document, options);
      if (result.ok) {
        return;
      }
      switch (result.reason) {
        case "viewer-unavailable":
          toast.error("PDF viewer is still initializing.");
          return;
        case "open-in-progress":
        case "stale-project":
          return;
        case "pdf-fetch-failed":
        case "viewer-open-failed":
          toast.error("Failed to open PDF", {
            description: result.message,
          });
          return;
      }
    },
    [openBackendDocument],
  );

  const uploadLocalDocument = useCallback(
    (
      viewerDocumentId: string,
      file: File,
      options: {
        failureToastDescription: (message: string) => string;
        projectOwnershipToken: ProjectOwnershipToken;
        uploadAttemptId?: string;
      },
    ) => {
      const projectOwnershipToken = options.projectOwnershipToken;
      const isCurrent = () =>
        isProjectOwnershipTokenCurrent(projectOwnershipToken);
      const targetProjectId = projectOwnershipToken.projectId;
      const uploadAttemptId = options.uploadAttemptId ?? crypto.randomUUID();
      setViewerState((current) =>
        applyLocalUploadStarted(
          current,
          viewerDocumentId,
          file.name,
          uploadAttemptId,
        ),
      );

      void uploadProjectDocument(
        apiUrl,
        targetProjectId,
        file,
        file.name,
        extractionSettings,
      )
        .then((doc) => {
          if (!isCurrent()) {
            return;
          }
          const command = commitLocalUploadCompletion({
            planCompletion: (current) =>
              planLocalUploadSyncedCompletion(
                current,
                viewerDocumentId,
                uploadAttemptId,
                doc.id,
                file.name,
              ),
            setViewerState,
          });
          if (!command || !isCurrent()) {
            return;
          }
          refreshProjectDocuments(targetProjectId);
          showUploadFinishedToast(file.name, doc);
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
          void refreshBackendDocumentChatAnchors(doc.id, { isCurrent });
        })
        .catch((error) => {
          if (!isCurrent()) {
            return;
          }
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          const command = commitLocalUploadCompletion({
            planCompletion: (current) =>
              planLocalUploadFailedCompletion(
                current,
                viewerDocumentId,
                uploadAttemptId,
                message,
                file.name,
              ),
            setViewerState,
          });
          if (!command || !isCurrent()) {
            return;
          }
          logApiError("Failed to upload document", error);
          refreshProjectDocuments(targetProjectId);
          toast.error("Upload failed", {
            description: options.failureToastDescription(message),
          });
        });
    },
    [
      apiUrl,
      docManagerRef,
      extractionSettings,
      isProjectOwnershipTokenCurrent,
      refreshBackendDocumentChatAnchors,
      refreshProjectDocuments,
      setSelectedDocumentIds,
      setViewerState,
      viewerDocumentsRef,
    ],
  );

  const openLocalDocument = useCallback(
    async (file: File): Promise<void> => {
      const initialProjectOwnershipToken = getProjectOwnershipToken();
      const isInitialProjectCurrent = () =>
        isProjectOwnershipTokenCurrent(initialProjectOwnershipToken);
      let projectOwnershipToken = initialProjectOwnershipToken;
      let docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }

      if (!projectOwnershipToken.projectId) {
        let targetProject: ProjectRead;
        try {
          const desiredName = projectNameFromFileName(file.name);
          const existingProject = await getProjectByName(apiUrl, desiredName);
          if (!isInitialProjectCurrent()) {
            return;
          }
          if (existingProject) {
            targetProject = existingProject;
            activateProject(targetProject);
          } else {
            try {
              targetProject = await createProject(desiredName);
            } catch (error) {
              if (isApiErrorCode(error, "project_name_conflict")) {
                if (!isInitialProjectCurrent()) {
                  return;
                }
                const conflictingProject = await getProjectByName(
                  apiUrl,
                  desiredName,
                );
                if (!isInitialProjectCurrent()) {
                  return;
                }
                if (!conflictingProject) throw error;
                targetProject = conflictingProject;
                activateProject(targetProject);
              } else {
                throw error;
              }
            }
          }

          projectOwnershipToken = getProjectOwnershipToken();
          const isTargetProjectCurrent = () =>
            isProjectOwnershipTokenCurrent(projectOwnershipToken);
          if (
            !isTargetProjectCurrent() ||
            projectOwnershipToken.projectId !== targetProject.id
          ) {
            return;
          }

          docManager = await waitForDocumentManager();
          if (!isTargetProjectCurrent()) {
            return;
          }
          if (!docManager) {
            toast.error("PDF viewer is still initializing.");
            return;
          }
        } catch (error) {
          if (!isInitialProjectCurrent()) {
            return;
          }
          logApiError("Failed to upload document", error);
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          toast.error("Upload failed", {
            description: message,
          });
          return;
        }
      }

      const isCurrent = () =>
        isProjectOwnershipTokenCurrent(projectOwnershipToken);
      const tempId = crypto.randomUUID();
      const uploadAttemptId = crypto.randomUUID();

      try {
        const buffer = await file.arrayBuffer();
        if (!isCurrent()) {
          return;
        }
        bufferCacheRef.current.set(tempId, buffer);
        fileCacheRef.current.set(tempId, file);

        const nextOrder = [...docManager.getDocumentOrder(), tempId];
        setViewerState((current) =>
          upsertViewerDocument(
            applyViewerDocumentOrder(current, nextOrder),
            createLocalUploadViewerDocumentSnapshot({
              viewerId: tempId,
              name: file.name,
              status: "loading",
              error: null,
              upload: { status: "uploading", attemptId: uploadAttemptId },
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

        if (!isCurrent()) {
          return;
        }
        syncFromManagerSafely(syncFromManager);
        uploadLocalDocument(tempId, file, {
          failureToastDescription: (message) =>
            `The PDF is viewable locally, but backend upload failed. ${message}`,
          projectOwnershipToken,
          uploadAttemptId,
        });
      } catch (error) {
        if (!isCurrent()) {
          return;
        }
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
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
      apiUrl,
      activateProject,
      bufferCacheRef,
      createProject,
      docManagerRef,
      fileCacheRef,
      getProjectOwnershipToken,
      isProjectOwnershipTokenCurrent,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
      uploadLocalDocument,
      viewerDocumentsRef,
      waitForDocumentManager,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      if (!localUploadCanRetry(viewerDocumentsRef.current[viewerDocumentId])) {
        return;
      }

      const file = fileCacheRef.current.get(viewerDocumentId);
      if (!file) {
        reportLocalUploadRetryPreconditionFailure({
          message: LOCAL_UPLOAD_RETRY_MISSING_FILE_MESSAGE,
          setViewerState,
          viewerDocumentId,
        });
        return;
      }

      const projectOwnershipToken = getProjectOwnershipToken();
      if (!projectOwnershipToken.projectId) {
        reportLocalUploadRetryPreconditionFailure({
          message: LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE,
          setViewerState,
          viewerDocumentId,
        });
        return;
      }

      uploadLocalDocument(viewerDocumentId, file, {
        failureToastDescription: (message) => message,
        projectOwnershipToken,
      });
    },
    [
      fileCacheRef,
      getProjectOwnershipToken,
      setViewerState,
      uploadLocalDocument,
      viewerDocumentsRef,
    ],
  );

  const activateDocument = useCallback(
    (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      docManager.setActiveDocument(documentId);
      setViewerState((current) =>
        applyViewerActiveDocument(current, documentId),
      );
    },
    [docManagerRef, setViewerState],
  );

  const closeDocument = useCallback(
    async (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      await taskToPromise(docManager.closeDocument(documentId));
      bufferCacheRef.current.delete(documentId);
      fileCacheRef.current.delete(documentId);
      syncFromManagerSafely(syncFromManager);
    },
    [bufferCacheRef, docManagerRef, fileCacheRef, syncFromManager],
  );

  const isDocumentOpen = useCallback(
    (documentId: string) =>
      viewerStateRef.current.openDocumentIds.includes(documentId),
    [viewerStateRef],
  );

  return {
    activateDocument,
    closeDocument,
    isDocumentOpen,
    openBackendDocument,
    openDocument,
    openLocalDocument,
    retryUpload,
  };
}
