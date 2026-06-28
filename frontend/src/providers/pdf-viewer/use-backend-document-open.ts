import {
  useCallback,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import { getDocumentPdfBuffer, type DocumentRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  applyViewerDocumentOrder,
  createProjectViewerDocumentSnapshot,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { BackendDocumentOpenResult } from "./backend-document-open";
import {
  pdfOpenErrorMessage,
  resolvedDocumentOrder,
  syncFromManagerSafely,
} from "./document-open-action-helpers";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "./embedpdf-capabilities";
import type { OpenDocumentOptions } from "./types";

interface UseBackendDocumentOpenOptions {
  apiUrl: string;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  getAdapterGeneration: () => number;
  isAdapterGenerationCurrent: (generation: number) => boolean;
  openingPromisesRef: RefObject<
    Map<string, Promise<BackendDocumentOpenResult>>
  >;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  syncFromManager: () => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

function staleGenerationResult(): BackendDocumentOpenResult {
  return {
    ok: false,
    reason: "stale-project",
    message: "Document open was cancelled because the project changed.",
  };
}

export function useBackendDocumentOpen({
  apiUrl,
  docManagerRef,
  getAdapterGeneration,
  isAdapterGenerationCurrent,
  openingPromisesRef,
  setSelectedDocumentIds,
  setViewerState,
  syncFromManager,
  viewerDocumentsRef,
}: UseBackendDocumentOpenOptions) {
  const openBackendDocumentShared = useCallback(
    (
      document: DocumentRead,
      generation: number,
    ): Promise<BackendDocumentOpenResult> => {
      const existingPromise = openingPromisesRef.current.get(document.id);
      if (existingPromise) {
        return existingPromise;
      }

      const openPromise = (async (): Promise<BackendDocumentOpenResult> => {
        const docManager = docManagerRef.current;
        if (!isAdapterGenerationCurrent(generation)) {
          return staleGenerationResult();
        }
        if (!docManager) {
          return {
            ok: false,
            reason: "viewer-unavailable",
            message: "PDF viewer is still initializing.",
          };
        }
        if (docManager.isDocumentOpen(document.id)) {
          syncFromManagerSafely(syncFromManager);
          return {
            ok: true,
            status: "already-open",
            viewerDocumentId: document.id,
          };
        }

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
          if (!isAdapterGenerationCurrent(generation)) {
            return staleGenerationResult();
          }
        } catch (error) {
          if (!isAdapterGenerationCurrent(generation)) {
            return staleGenerationResult();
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
              autoActivate: false,
            }),
          );
        } catch (error) {
          if (!isAdapterGenerationCurrent(generation)) {
            return staleGenerationResult();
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

        if (!isAdapterGenerationCurrent(generation)) {
          return staleGenerationResult();
        }
        syncFromManagerSafely(syncFromManager);
        if (!isAdapterGenerationCurrent(generation)) {
          return staleGenerationResult();
        }
        return {
          ok: true,
          status: "opened",
          viewerDocumentId: document.id,
        };
      })().finally(() => {
        openingPromisesRef.current.delete(document.id);
      });

      openingPromisesRef.current.set(document.id, openPromise);
      return openPromise;
    },
    [
      apiUrl,
      docManagerRef,
      isAdapterGenerationCurrent,
      openingPromisesRef,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
      viewerDocumentsRef,
    ],
  );

  const openBackendDocument = useCallback(
    async (
      document: DocumentRead,
      options: OpenDocumentOptions = {},
    ): Promise<BackendDocumentOpenResult> => {
      const generation = getAdapterGeneration();
      const autoActivate = options.autoActivate ?? true;
      const docManager = docManagerRef.current;
      if (!isAdapterGenerationCurrent(generation)) {
        return staleGenerationResult();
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

      const result = await openBackendDocumentShared(document, generation);
      if (!result.ok || !isAdapterGenerationCurrent(generation)) {
        return !result.ok ? result : staleGenerationResult();
      }
      if (autoActivate) {
        const currentDocManager = docManagerRef.current;
        if (
          currentDocManager &&
          currentDocManager.isDocumentOpen(result.viewerDocumentId)
        ) {
          currentDocManager.setActiveDocument(result.viewerDocumentId);
          syncFromManagerSafely(syncFromManager);
        }
      }
      return result;
    },
    [
      docManagerRef,
      getAdapterGeneration,
      isAdapterGenerationCurrent,
      openBackendDocumentShared,
      syncFromManager,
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

  return { openBackendDocument, openDocument };
}
