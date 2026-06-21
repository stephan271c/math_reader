import {
  useCallback,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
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
import { isDocumentRetryableFailure } from "@/lib/document-status";
import { logApiError } from "@/lib/frontend-logger";
import {
  applyViewerActiveDocument,
  applyViewerDocumentOrder,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { projectNameFromFileName } from "@/lib/projects";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "./embedpdf-capabilities";
import type {
  LocalDocumentUploadCacheEntry,
  LocalDocumentUploadRequest,
  OpenDocumentOptions,
} from "./types";

interface UseDocumentOpenActionsOptions {
  apiUrl: string;
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  createProject: (name: string) => Promise<ProjectRead>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  extractionSettings: ExtractionPipelineSettings;
  hasPendingAnnotationSave: (documentId: string) => boolean;
  idMapRef: RefObject<Map<string, string>>;
  openingRef: RefObject<Set<string>>;
  projectId: string;
  refreshDocumentChatAnchors: (documentId: string) => Promise<void>;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  scheduleAnnotationAutosave: (documentId: string) => void;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  syncFromManager: () => void;
  syncResolvedDocumentSelection: () => void;
  uploadCacheRef: RefObject<Map<string, LocalDocumentUploadCacheEntry>>;
  viewerOpenDocumentIds: string[];
}

function showUploadFinishedToast(documentTitle: string, document: DocumentRead) {
  if (isDocumentRetryableFailure(document)) {
    toast.warning("PDF saved, OCR could not be queued", {
      description: `${documentTitle} is synced to the project. Retry OCR from the document list.`,
    });
    return;
  }

  toast.success("Upload complete", {
    description: `${documentTitle} is now synced to the project.`,
  });
}

export function useDocumentOpenActions({
  apiUrl,
  bufferCacheRef,
  createProject,
  docManagerRef,
  extractionSettings,
  hasPendingAnnotationSave,
  idMapRef,
  openingRef,
  projectId,
  refreshDocumentChatAnchors,
  refreshProjectDocuments,
  scheduleAnnotationAutosave,
  setSelectedDocumentIds,
  setViewerState,
  syncFromManager,
  syncResolvedDocumentSelection,
  uploadCacheRef,
  viewerOpenDocumentIds,
}: UseDocumentOpenActionsOptions) {
  const openDocument = useCallback(
    async (document: DocumentRead, options: OpenDocumentOptions = {}) => {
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
        upsertViewerDocument(applyViewerDocumentOrder(current, nextOrder), {
          id: document.id,
          name: document.title,
          status: "loading",
          error: null,
        }),
      );
      setSelectedDocumentIds(nextOrder);

      try {
        const buffer = await getDocumentPdfBuffer(document.id, apiUrl);
        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: document.title,
            documentId: document.id,
            autoActivate,
          }),
        );
        syncFromManager();
        await refreshDocumentChatAnchors(document.id);
      } catch (error) {
        logApiError("Failed to open PDF", error);
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
        setViewerState((current) =>
          upsertViewerDocument(current, {
            id: document.id,
            name: document.title,
            status: "error",
            error: message,
          }),
        );
        syncFromManager();
        toast.error("Failed to open PDF", {
          description: message,
        });
      } finally {
        openingRef.current.delete(document.id);
      }
    },
    [
      apiUrl,
      docManagerRef,
      openingRef,
      refreshDocumentChatAnchors,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
    ],
  );

  const openLocalDocument = useCallback(
    async (request: LocalDocumentUploadRequest): Promise<string | null> => {
      const { file } = request;
      const documentTitle = request.title.trim();
      if (!documentTitle) {
        toast.error("Document title is required.");
        return null;
      }

      const docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return null;
      }

      if (!projectId) {
        try {
          const desiredName = projectNameFromFileName(file.name);
          let project = await getProjectByName(apiUrl, desiredName);
          if (!project) {
            try {
              project = await createProject(desiredName);
            } catch (error) {
              if (isApiErrorCode(error, "project_name_conflict")) {
                project = await getProjectByName(apiUrl, desiredName);
              }
              if (!project) throw error;
            }
          }
          const document = await uploadProjectDocument(
            apiUrl,
            project.id,
            file,
            documentTitle,
            extractionSettings,
          );
          refreshProjectDocuments(project.id);
          setSelectedDocumentIds([document.id]);
          showUploadFinishedToast(documentTitle, document);
          return document.id;
        } catch (error) {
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
        bufferCacheRef.current.set(tempId, buffer);
        uploadCacheRef.current.set(tempId, { file, title: documentTitle });

        const nextOrder = [...docManager.getDocumentOrder(), tempId];
        setViewerState((current) =>
          upsertViewerDocument(applyViewerDocumentOrder(current, nextOrder), {
            id: tempId,
            name: documentTitle,
            status: "loading",
            error: null,
            uploadStatus: "uploading",
          }),
        );
        setSelectedDocumentIds(nextOrder);

        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: documentTitle,
            documentId: tempId,
            autoActivate: true,
          }),
        );

        syncFromManager();

        // Fire-and-forget background upload.
        void uploadProjectDocument(
          apiUrl,
          projectId,
          file,
          documentTitle,
          extractionSettings,
        )
          .then((doc) => {
            idMapRef.current.set(tempId, doc.id);
            setViewerState((current) =>
              upsertViewerDocument(current, {
                id: tempId,
                name: current.documents[tempId]?.name ?? documentTitle,
                status: current.documents[tempId]?.status ?? "loaded",
                error: null,
                uploadStatus: "synced",
              }),
            );
            refreshProjectDocuments(projectId);
            showUploadFinishedToast(documentTitle, doc);
            syncResolvedDocumentSelection();
            void refreshDocumentChatAnchors(tempId);
            if (hasPendingAnnotationSave(tempId)) {
              scheduleAnnotationAutosave(tempId);
            }
          })
          .catch((error) => {
            logApiError("Failed to upload document", error);
            const message =
              error instanceof Error ? error.message : "Upload failed.";
            setViewerState((current) =>
              upsertViewerDocument(current, {
                id: tempId,
                name: current.documents[tempId]?.name ?? documentTitle,
                status: current.documents[tempId]?.status ?? "loaded",
                error: null,
                uploadStatus: "error",
              }),
            );
            refreshProjectDocuments(projectId);
            toast.error("Upload failed", {
              description: `The PDF is viewable locally, but backend upload failed. ${message}`,
            });
          });

        return tempId;
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
        setViewerState((current) =>
          upsertViewerDocument(current, {
            id: tempId,
            name: documentTitle,
            status: "error",
            error: message,
            uploadStatus: "error",
          }),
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
      hasPendingAnnotationSave,
      idMapRef,
      projectId,
      refreshDocumentChatAnchors,
      refreshProjectDocuments,
      scheduleAnnotationAutosave,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
      syncResolvedDocumentSelection,
      uploadCacheRef,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const upload = uploadCacheRef.current.get(viewerDocumentId);
      const documentTitle = upload?.title.trim();
      if (!upload || !projectId || !documentTitle) return;

      setViewerState((current) =>
        upsertViewerDocument(current, {
          id: viewerDocumentId,
          name: current.documents[viewerDocumentId]?.name ?? documentTitle,
          status: current.documents[viewerDocumentId]?.status ?? "loaded",
          error: null,
          uploadStatus: "uploading",
        }),
      );

      void uploadProjectDocument(
        apiUrl,
        projectId,
        upload.file,
        documentTitle,
        extractionSettings,
      )
        .then((doc) => {
          idMapRef.current.set(viewerDocumentId, doc.id);
          setViewerState((current) =>
            upsertViewerDocument(current, {
              id: viewerDocumentId,
              name: current.documents[viewerDocumentId]?.name ?? documentTitle,
              status: current.documents[viewerDocumentId]?.status ?? "loaded",
              error: null,
              uploadStatus: "synced",
            }),
          );
          refreshProjectDocuments(projectId);
          showUploadFinishedToast(documentTitle, doc);
          syncResolvedDocumentSelection();
          void refreshDocumentChatAnchors(viewerDocumentId);
          if (hasPendingAnnotationSave(viewerDocumentId)) {
            scheduleAnnotationAutosave(viewerDocumentId);
          }
        })
        .catch((error) => {
          logApiError("Failed to retry document upload", error);
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          setViewerState((current) =>
            upsertViewerDocument(current, {
              id: viewerDocumentId,
              name: current.documents[viewerDocumentId]?.name ?? documentTitle,
              status: current.documents[viewerDocumentId]?.status ?? "loaded",
              error: null,
              uploadStatus: "error",
            }),
          );
          refreshProjectDocuments(projectId);
          toast.error("Upload failed", {
            description: message,
          });
        });
    },
    [
      apiUrl,
      extractionSettings,
      hasPendingAnnotationSave,
      idMapRef,
      projectId,
      refreshDocumentChatAnchors,
      refreshProjectDocuments,
      scheduleAnnotationAutosave,
      setViewerState,
      syncResolvedDocumentSelection,
      uploadCacheRef,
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
      idMapRef.current.delete(documentId);
      bufferCacheRef.current.delete(documentId);
      uploadCacheRef.current.delete(documentId);
      syncFromManager();
    },
    [
      bufferCacheRef,
      docManagerRef,
      idMapRef,
      syncFromManager,
      uploadCacheRef,
    ],
  );

  const isDocumentOpen = useCallback(
    (documentId: string) => viewerOpenDocumentIds.includes(documentId),
    [viewerOpenDocumentIds],
  );

  const resolveDocumentId = useCallback(
    (viewerId: string): string => idMapRef.current.get(viewerId) ?? viewerId,
    [idMapRef],
  );

  return {
    activateDocument,
    closeDocument,
    isDocumentOpen,
    openDocument,
    openLocalDocument,
    resolveDocumentId,
    retryUpload,
  };
}
