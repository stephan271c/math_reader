import { useMemo, type RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  pdfOpenErrorMessage,
  resolvedDocumentOrder,
  syncFromManagerSafely,
} from "@/providers/pdf-viewer/document-open-action-helpers";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "@/providers/pdf-viewer/embedpdf-capabilities";
import type { LocalUploadAdapterPort } from "./use-local-upload-actions";

interface UseLocalUploadAdapterOptions {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  getAdapterGeneration: () => number;
  hasPreview: (viewerDocumentId: string) => boolean;
  isAdapterGenerationCurrent: (generation: number) => boolean;
  openLocalPreviewDocument: (input: {
    fileName: string;
    openDocumentIds: string[];
    viewerDocumentId: string;
  }) => void;
  removeClosedViewerDocument: (viewerDocumentId: string) => void;
  syncFromManager: () => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

export function useLocalUploadAdapter({
  bufferCacheRef,
  docManagerRef,
  getAdapterGeneration,
  hasPreview,
  isAdapterGenerationCurrent,
  openLocalPreviewDocument,
  removeClosedViewerDocument,
  syncFromManager,
  viewerDocumentsRef,
}: UseLocalUploadAdapterOptions): LocalUploadAdapterPort {
  return useMemo<LocalUploadAdapterPort>(
    () => ({
      currentDocumentOrder: () =>
        docManagerRef.current?.getDocumentOrder() ?? null,
      hasPreview,
      openPreview: async ({ file, fileName, openDocumentIds, tempId }) => {
        const generation = getAdapterGeneration();
        const docManager = docManagerRef.current;
        if (!docManager) {
          throw new Error("PDF viewer is still initializing.");
        }

        openLocalPreviewDocument({
          fileName,
          openDocumentIds,
          viewerDocumentId: tempId,
        });

        const cleanupPreviewArtifacts = async (
          closeManagerDocument: boolean,
        ) => {
          bufferCacheRef.current.delete(tempId);
          if (closeManagerDocument && docManager.isDocumentOpen(tempId)) {
            try {
              await taskToPromise(docManager.closeDocument(tempId));
            } catch {
              // Best-effort cleanup; the public preview state is still removed below.
            }
          }
          removeClosedViewerDocument(tempId);
        };

        try {
          const buffer = await file.arrayBuffer();
          if (!isAdapterGenerationCurrent(generation) || !hasPreview(tempId)) {
            await cleanupPreviewArtifacts(false);
            return false;
          }
          bufferCacheRef.current.set(tempId, buffer);
          await taskToPromise(
            docManager.openDocumentBuffer({
              autoActivate: true,
              buffer,
              documentId: tempId,
              name: fileName,
            }),
          );
          if (!isAdapterGenerationCurrent(generation) || !hasPreview(tempId)) {
            await cleanupPreviewArtifacts(true);
            return false;
          }
          syncFromManagerSafely(syncFromManager);
          return true;
        } catch (error) {
          if (!isAdapterGenerationCurrent(generation) || !hasPreview(tempId)) {
            await cleanupPreviewArtifacts(false);
            return false;
          }
          bufferCacheRef.current.delete(tempId);
          removeClosedViewerDocument(tempId);
          syncFromManagerSafely(syncFromManager);
          throw new Error(pdfOpenErrorMessage(error));
        }
      },
      removePreview: (viewerDocumentId) => {
        bufferCacheRef.current.delete(viewerDocumentId);
        removeClosedViewerDocument(viewerDocumentId);
        syncFromManagerSafely(syncFromManager);
      },
      resolveSelectedDocumentIds: ({
        backendDocumentIdOverrides = {},
        documentOrder,
        localUploadBackendDocumentIds,
      }) => {
        const order =
          documentOrder ?? docManagerRef.current?.getDocumentOrder();
        if (!order) {
          return null;
        }
        return resolvedDocumentOrder(
          order,
          viewerDocumentsRef.current,
          backendDocumentIdOverrides,
          { localUploadBackendDocumentIds },
        );
      },
    }),
    [
      bufferCacheRef,
      docManagerRef,
      getAdapterGeneration,
      hasPreview,
      isAdapterGenerationCurrent,
      openLocalPreviewDocument,
      removeClosedViewerDocument,
      syncFromManager,
      viewerDocumentsRef,
    ],
  );
}
