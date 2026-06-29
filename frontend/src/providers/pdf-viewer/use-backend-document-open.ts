import { useCallback, useRef, type RefObject } from "react";
import { toast } from "sonner";

import { getDocumentPdfBuffer, type DocumentRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import type { BackendDocumentOpenResult } from "./backend-document-open";
import {
  pdfOpenErrorMessage,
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
  syncFromManager: () => void;
}

type InFlightBackendDocumentOpen = {
  generation: number;
  promise: Promise<BackendDocumentOpenResult>;
};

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
  syncFromManager,
}: UseBackendDocumentOpenOptions) {
  const openingPromisesRef = useRef<Map<string, InFlightBackendDocumentOpen>>(
    new Map(),
  );

  const openBackendDocumentShared = useCallback(
    (
      document: DocumentRead,
      generation: number,
    ): Promise<BackendDocumentOpenResult> => {
      const existingOpen = openingPromisesRef.current.get(document.id);
      if (existingOpen?.generation === generation) {
        return existingOpen.promise;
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
        const currentOpen = openingPromisesRef.current.get(document.id);
        if (
          currentOpen?.generation === generation &&
          currentOpen.promise === openPromise
        ) {
          openingPromisesRef.current.delete(document.id);
        }
      });

      openingPromisesRef.current.set(document.id, {
        generation,
        promise: openPromise,
      });
      return openPromise;
    },
    [apiUrl, docManagerRef, isAdapterGenerationCurrent, syncFromManager],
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
