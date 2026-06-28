import {
  useCallback,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";

import {
  type ExtractionPipelineSettings,
  type ProjectRead,
} from "@/lib/backend-api";
import {
  applyViewerActiveDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { LocalUploadDraft } from "@/lib/workspace-state-store";
import type { BackendDocumentOpenResult } from "./backend-document-open";
import {
  syncFromManagerSafely,
  uploadFinishedToastForDocument,
} from "./document-open-action-helpers";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "./embedpdf-capabilities";
import { useBackendDocumentOpen } from "./use-backend-document-open";
import { useLocalUploadActions } from "./use-local-upload-actions";

export { uploadFinishedToastForDocument };

interface UseDocumentOpenActionsOptions {
  apiUrl: string;
  activateProject: (project: ProjectRead) => void;
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  createProject: (name: string) => Promise<ProjectRead>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  extractionSettings: ExtractionPipelineSettings;
  getAdapterGeneration: () => number;
  getCurrentProjectId: () => string;
  isAdapterGenerationCurrent: (generation: number) => boolean;
  openingPromisesRef: RefObject<
    Map<string, Promise<BackendDocumentOpenResult>>
  >;
  projectId: string;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
  removeLocalUpload: (tempId: string) => void;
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
  viewerStateRef: RefObject<ViewerState>;
  waitForDocumentManager: () => Promise<DocumentManagerCapability | null>;
}

export function useDocumentOpenActions({
  apiUrl,
  activateProject,
  bufferCacheRef,
  createProject,
  docManagerRef,
  extractionSettings,
  getAdapterGeneration,
  getCurrentProjectId,
  isAdapterGenerationCurrent,
  openingPromisesRef,
  projectId,
  refreshProjectDocuments,
  removeLocalUpload,
  setLocalUploadStatus,
  setLocalUploadStatusForAttempt,
  setSelectedDocumentIds,
  setViewerState,
  syncFromManager,
  upsertLocalUpload,
  viewerDocumentsRef,
  viewerStateRef,
  waitForDocumentManager,
}: UseDocumentOpenActionsOptions) {
  const { openBackendDocument, openDocument } = useBackendDocumentOpen({
    apiUrl,
    docManagerRef,
    getAdapterGeneration,
    isAdapterGenerationCurrent,
    openingPromisesRef,
    setSelectedDocumentIds,
    setViewerState,
    syncFromManager,
    viewerDocumentsRef,
  });

  const { openLocalDocument, retryUpload } = useLocalUploadActions({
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
  });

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
      syncFromManagerSafely(syncFromManager);
    },
    [docManagerRef, setViewerState, syncFromManager],
  );

  const closeDocument = useCallback(
    async (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      await taskToPromise(docManager.closeDocument(documentId));
      bufferCacheRef.current.delete(documentId);
      removeLocalUpload(documentId);
      syncFromManagerSafely(syncFromManager);
    },
    [bufferCacheRef, docManagerRef, removeLocalUpload, syncFromManager],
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
