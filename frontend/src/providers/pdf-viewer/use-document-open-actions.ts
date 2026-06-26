import {
  useCallback,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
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
import { documentProcessingRetryIntentsForDocument } from "@/lib/document-processing-retry-intents";
import { logApiError } from "@/lib/frontend-logger";
import {
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  applyLocalUploadSynced,
  applyViewerActiveDocument,
  applyViewerDocumentOrder,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { projectNameFromFileName } from "@/lib/projects";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "./embedpdf-capabilities";
import type { ChatAnchorRefreshOptions, OpenDocumentOptions } from "./types";
import type { ProjectOwnershipToken } from "../project-transition";

interface UseDocumentOpenActionsOptions {
  apiUrl: string;
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  createProject: (name: string) => Promise<ProjectRead>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  extractionSettings: ExtractionPipelineSettings;
  fileCacheRef: RefObject<Map<string, File>>;
  getProjectOwnershipToken: () => ProjectOwnershipToken;
  isProjectOwnershipTokenCurrent: (token: ProjectOwnershipToken) => boolean;
  openingRef: RefObject<Set<string>>;
  projectId: string;
  refreshBackendDocumentChatAnchors: (
    backendDocumentId: string,
    options?: ChatAnchorRefreshOptions,
  ) => Promise<void>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  syncFromManager: () => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  viewerOpenDocumentIds: string[];
}

export function uploadFinishedToastForDocument(
  fileName: string,
  document: Pick<DocumentRead, "id" | "status">,
): { description: string; level: "success" | "warning"; title: string } {
  const retryIntents = documentProcessingRetryIntentsForDocument(document);
  if (retryIntents.some((intent) => intent.type === "retry-ocr")) {
    return {
      level: "warning",
      title: "PDF saved, OCR could not be queued",
      description: `${fileName} is synced to the project. Retry OCR from the document list.`,
    };
  }

  if (retryIntents.some((intent) => intent.type.endsWith("-statements"))) {
    return {
      level: "warning",
      title: "PDF saved, statement extraction failed",
      description: `${fileName} is synced to the project. Resume or restart extraction from the document list.`,
    };
  }

  if (document.status === "indexing_failed") {
    return {
      level: "warning",
      title: "PDF saved, indexing failed",
      description: `${fileName} is synced to the project, but indexing did not finish.`,
    };
  }

  return {
    level: "success",
    title: "Upload complete",
    description: `${fileName} is now synced to the project.`,
  };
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

function commitLocalUploadSyncedCompletion({
  backendDocumentId,
  fileName,
  setViewerState,
  viewerDocumentId,
  viewerDocumentsRef,
}: {
  backendDocumentId: string;
  fileName: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}): boolean {
  const before = viewerDocumentsRef.current[viewerDocumentId];
  if (before?.source !== "local-upload") {
    return false;
  }

  flushSync(() => {
    setViewerState((current) =>
      current.documents[viewerDocumentId]?.source === "local-upload"
        ? applyLocalUploadSynced(
            current,
            viewerDocumentId,
            backendDocumentId,
            fileName,
          )
        : current,
    );
  });

  const after = viewerDocumentsRef.current[viewerDocumentId];
  return (
    before !== after &&
    after?.source === "local-upload" &&
    after.upload.status === "synced" &&
    after.upload.backendDocumentId === backendDocumentId
  );
}

function commitLocalUploadFailedCompletion({
  fileName,
  message,
  setViewerState,
  viewerDocumentId,
  viewerDocumentsRef,
}: {
  fileName: string;
  message: string;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentId: string;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}): boolean {
  const before = viewerDocumentsRef.current[viewerDocumentId];
  if (before?.source !== "local-upload") {
    return false;
  }

  flushSync(() => {
    setViewerState((current) =>
      current.documents[viewerDocumentId]?.source === "local-upload"
        ? applyLocalUploadFailed(current, viewerDocumentId, message, fileName)
        : current,
    );
  });

  const after = viewerDocumentsRef.current[viewerDocumentId];
  return (
    before !== after &&
    after?.source === "local-upload" &&
    after.upload.status === "error" &&
    after.upload.message === message
  );
}

export function useDocumentOpenActions({
  apiUrl,
  bufferCacheRef,
  createProject,
  docManagerRef,
  extractionSettings,
  fileCacheRef,
  getProjectOwnershipToken,
  isProjectOwnershipTokenCurrent,
  openingRef,
  projectId,
  refreshBackendDocumentChatAnchors,
  refreshProjectDocuments,
  setSelectedDocumentIds,
  setViewerState,
  syncFromManager,
  viewerDocumentsRef,
  viewerOpenDocumentIds,
}: UseDocumentOpenActionsOptions) {
  const uploadAttemptTokensRef = useRef<Record<string, symbol>>({});

  const openDocument = useCallback(
    async (document: DocumentRead, options: OpenDocumentOptions = {}) => {
      const projectOwnershipToken = getProjectOwnershipToken();
      const isCurrent = () =>
        isProjectOwnershipTokenCurrent(projectOwnershipToken);
      const autoActivate = options.autoActivate ?? true;
      const docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }
      if (docManager.isDocumentOpen(document.id)) {
        if (autoActivate) {
          docManager.setActiveDocument(document.id);
        }
        syncFromManager();
        return;
      }
      if (openingRef.current.has(document.id)) {
        return;
      }

      openingRef.current.add(document.id);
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

      try {
        const buffer = await getDocumentPdfBuffer(document.id, apiUrl);
        if (!isCurrent()) {
          return;
        }
        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: document.title,
            documentId: document.id,
            autoActivate,
          }),
        );
        if (!isCurrent()) {
          return;
        }
        syncFromManager();
        await refreshBackendDocumentChatAnchors(document.id, { isCurrent });
      } catch (error) {
        if (!isCurrent()) {
          return;
        }
        logApiError("Failed to open PDF", error);
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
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
        syncFromManager();
        toast.error("Failed to open PDF", {
          description: message,
        });
      } finally {
        if (isCurrent()) {
          openingRef.current.delete(document.id);
        }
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

  const uploadLocalDocument = useCallback(
    (
      viewerDocumentId: string,
      file: File,
      options: { failureToastDescription: (message: string) => string },
    ) => {
      const projectOwnershipToken = getProjectOwnershipToken();
      const isCurrent = () =>
        isProjectOwnershipTokenCurrent(projectOwnershipToken);
      const targetProjectId = projectOwnershipToken.projectId;
      const uploadAttemptToken = Symbol(viewerDocumentId);
      uploadAttemptTokensRef.current[viewerDocumentId] = uploadAttemptToken;
      const isCurrentUploadAttempt = () =>
        uploadAttemptTokensRef.current[viewerDocumentId] === uploadAttemptToken;
      setViewerState((current) =>
        applyLocalUploadStarted(current, viewerDocumentId, file.name),
      );

      void uploadProjectDocument(
        apiUrl,
        targetProjectId,
        file,
        file.name,
        extractionSettings,
      )
        .then((doc) => {
          if (!isCurrent() || !isCurrentUploadAttempt()) {
            return;
          }
          const completionApplied = commitLocalUploadSyncedCompletion({
            backendDocumentId: doc.id,
            fileName: file.name,
            setViewerState,
            viewerDocumentId,
            viewerDocumentsRef,
          });
          if (!completionApplied || !isCurrent() || !isCurrentUploadAttempt()) {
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
          if (!isCurrent() || !isCurrentUploadAttempt()) {
            return;
          }
          logApiError("Failed to upload document", error);
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          const completionApplied = commitLocalUploadFailedCompletion({
            fileName: file.name,
            message,
            setViewerState,
            viewerDocumentId,
            viewerDocumentsRef,
          });
          if (!completionApplied || !isCurrent() || !isCurrentUploadAttempt()) {
            return;
          }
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
      getProjectOwnershipToken,
      isProjectOwnershipTokenCurrent,
      refreshBackendDocumentChatAnchors,
      refreshProjectDocuments,
      setSelectedDocumentIds,
      setViewerState,
      viewerDocumentsRef,
    ],
  );

  const openLocalDocument = useCallback(
    async (file: File): Promise<string | null> => {
      const initialProjectOwnershipToken = getProjectOwnershipToken();
      let isCurrent = () =>
        isProjectOwnershipTokenCurrent(initialProjectOwnershipToken);
      const docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return null;
      }

      if (!projectId) {
        try {
          const desiredName = projectNameFromFileName(file.name);
          let project = await getProjectByName(apiUrl, desiredName);
          if (!isCurrent()) {
            return null;
          }
          if (!project) {
            try {
              project = await createProject(desiredName);
              const createdProjectOwnershipToken = getProjectOwnershipToken();
              isCurrent = () =>
                isProjectOwnershipTokenCurrent(createdProjectOwnershipToken);
            } catch (error) {
              if (isApiErrorCode(error, "project_name_conflict")) {
                project = await getProjectByName(apiUrl, desiredName);
                if (!isCurrent()) {
                  return null;
                }
              }
              if (!project) throw error;
            }
          }
          if (!isCurrent()) {
            return null;
          }
          const document = await uploadProjectDocument(
            apiUrl,
            project.id,
            file,
            file.name,
            extractionSettings,
          );
          if (!isCurrent()) {
            return null;
          }
          refreshProjectDocuments(project.id);
          setSelectedDocumentIds([document.id]);
          showUploadFinishedToast(file.name, document);
          return document.id;
        } catch (error) {
          if (!isCurrent()) {
            return null;
          }
          logApiError("Failed to upload document", error);
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          toast.error("Upload failed", {
            description: message,
          });
          return null;
        }
      }

      const tempId = crypto.randomUUID();

      try {
        const buffer = await file.arrayBuffer();
        if (!isCurrent()) {
          return null;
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
              upload: { status: "uploading" },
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
          return null;
        }
        syncFromManager();
        uploadLocalDocument(tempId, file, {
          failureToastDescription: (message) =>
            `The PDF is viewable locally, but backend upload failed. ${message}`,
        });

        return tempId;
      } catch (error) {
        if (!isCurrent()) {
          return null;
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
        syncFromManager();
        toast.error("Failed to open PDF", { description: message });
        return null;
      }
    },
    [
      apiUrl,
      bufferCacheRef,
      createProject,
      docManagerRef,
      extractionSettings,
      fileCacheRef,
      getProjectOwnershipToken,
      isProjectOwnershipTokenCurrent,
      projectId,
      refreshProjectDocuments,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
      uploadLocalDocument,
      viewerDocumentsRef,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const file = fileCacheRef.current.get(viewerDocumentId);
      if (!file || !projectId) return;

      uploadLocalDocument(viewerDocumentId, file, {
        failureToastDescription: (message) => message,
      });
    },
    [fileCacheRef, projectId, uploadLocalDocument],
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
      syncFromManager();
    },
    [bufferCacheRef, docManagerRef, fileCacheRef, syncFromManager],
  );

  const isDocumentOpen = useCallback(
    (documentId: string) => viewerOpenDocumentIds.includes(documentId),
    [viewerOpenDocumentIds],
  );

  return {
    activateDocument,
    closeDocument,
    isDocumentOpen,
    openDocument,
    openLocalDocument,
    retryUpload,
  };
}
