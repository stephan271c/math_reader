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
      openPreview: ({ fileName, openDocumentIds, viewerDocumentId }) => {
        openLocalPreviewDocument({
          fileName,
          openDocumentIds,
          viewerDocumentId,
        });
      },
      openPreviewBuffer: async ({ file, fileName, viewerDocumentId }) => {
        const generation = getAdapterGeneration();
        const docManager = docManagerRef.current;
        if (!docManager) {
          throw new Error("PDF viewer is still initializing.");
        }

        try {
          const buffer = await file.arrayBuffer();
          if (!isAdapterGenerationCurrent(generation)) {
            return false;
          }
          bufferCacheRef.current.set(viewerDocumentId, buffer);
          await taskToPromise(
            docManager.openDocumentBuffer({
              autoActivate: true,
              buffer,
              documentId: viewerDocumentId,
              name: fileName,
            }),
          );
          if (!isAdapterGenerationCurrent(generation)) {
            return false;
          }
          syncFromManagerSafely(syncFromManager);
          return true;
        } catch (error) {
          if (!isAdapterGenerationCurrent(generation)) {
            return false;
          }
          throw new Error(pdfOpenErrorMessage(error));
        }
      },
      removePreview: (viewerDocumentId) => {
        bufferCacheRef.current.delete(viewerDocumentId);
        removeClosedViewerDocument(viewerDocumentId);
        syncFromManagerSafely(syncFromManager);
      },
      resolveSelection: ({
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
