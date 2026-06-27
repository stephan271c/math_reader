import {
  useCallback,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import { resolveDocumentSelection } from "@/lib/backend-api";
import {
  isPendingSelectionValidationError,
  type PendingSelection,
} from "@/lib/chat-scope";
import {
  buildPendingSelectionFromEmbedPdf,
  pendingSelectionFromResolutionFailure,
  pendingSelectionFromResolvedSelection,
} from "@/lib/embedpdf-selection";
import { logApiError } from "@/lib/frontend-logger";
import {
  normalizeRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf-highlights";
import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type {
  EmbedPdfFormattedSelection,
  EmbedPdfSelectionCapability,
} from "./embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./types";

interface UseSelectionResolutionOptions {
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  highlightOpenDocumentRegions: (
    documentId: string,
    regions: DrawableHighlightRegion[],
  ) => void;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

export function useSelectionResolution({
  apiUrl,
  clearDocumentHighlights,
  highlightOpenDocumentRegions,
  setPendingSelection,
  viewerDocumentsRef,
}: UseSelectionResolutionOptions) {
  const selectionRequestRef = useRef(0);

  const beginSelectionRequest = useCallback(() => {
    const requestId = selectionRequestRef.current + 1;
    selectionRequestRef.current = requestId;
    return requestId;
  }, []);

  const cancelPendingSelectionRequests = useCallback(() => {
    selectionRequestRef.current += 1;
  }, []);

  const isActiveSelectionRequest = useCallback(
    (requestId: number) => selectionRequestRef.current === requestId,
    [],
  );

  const clearPendingSelectionForDocument = useCallback(
    (viewerDocumentId: string) => {
      cancelPendingSelectionRequests();
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId,
      });
      const backendDocumentId = backendDocumentIdForViewerId(
        { documents: viewerDocumentsRef.current },
        viewerDocumentId,
      );
      setPendingSelection((current) => {
        if (!current) {
          return current;
        }

        if (current.identity.viewerDocumentId === viewerDocumentId) {
          return null;
        }

        if (
          current.identity.type === "backend" &&
          current.identity.backendDocumentId === backendDocumentId
        ) {
          return null;
        }

        return current;
      });
    },
    [
      cancelPendingSelectionRequests,
      clearDocumentHighlights,
      setPendingSelection,
      viewerDocumentsRef,
    ],
  );

  const syncPendingSelection = useCallback(
    async (
      capability: EmbedPdfSelectionCapability,
      documentId: string,
      hasSelection: boolean,
    ) => {
      if (!hasSelection) {
        clearPendingSelectionForDocument(documentId);
        return;
      }

      const requestId = beginSelectionRequest();

      let formattedSelections: EmbedPdfFormattedSelection[];
      let textSegments: string[];
      try {
        const scope = capability.forDocument(documentId);
        formattedSelections = scope.getFormattedSelection();
        textSegments = await scope.getSelectedText().toPromise();
      } catch {
        if (isActiveSelectionRequest(requestId)) {
          clearPendingSelectionForDocument(documentId);
        }
        return;
      }

      if (!isActiveSelectionRequest(requestId)) {
        return;
      }

      let rawSelection: PendingSelection | null;
      try {
        rawSelection = buildPendingSelectionFromEmbedPdf(
          documentId,
          formattedSelections,
          textSegments,
          viewerDocumentsRef.current[documentId]?.name,
        );
      } catch {
        if (isActiveSelectionRequest(requestId)) {
          clearPendingSelectionForDocument(documentId);
        }
        return;
      }

      if (!rawSelection) {
        clearPendingSelectionForDocument(documentId);
        return;
      }

      const backendDocumentId = backendDocumentIdForViewerId(
        { documents: viewerDocumentsRef.current },
        documentId,
      );
      if (!backendDocumentId) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: rawSelection.identity.viewerDocumentId,
        });
        setPendingSelection((current) => {
          if (!isActiveSelectionRequest(requestId)) {
            return current;
          }
          return rawSelection;
        });
        return;
      }

      const applyResolutionFailureFallback = (error: unknown) => {
        if (!isActiveSelectionRequest(requestId)) {
          return;
        }

        logApiError("Selection resolution failed", error);
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: rawSelection.identity.viewerDocumentId,
        });
        setPendingSelection((current) => {
          if (!isActiveSelectionRequest(requestId)) {
            return current;
          }
          return pendingSelectionFromResolutionFailure(
            rawSelection,
            backendDocumentId,
          );
        });
        toast.error("Selection resolution failed", {
          description:
            "Using raw PDF text because OCR or alignment is unavailable.",
        });
      };

      let resolved: Awaited<ReturnType<typeof resolveDocumentSelection>>;
      try {
        resolved = await resolveDocumentSelection(apiUrl, backendDocumentId, {
          pages: rawSelection.pages,
          text: rawSelection.text,
        });
      } catch (error) {
        applyResolutionFailureFallback(error);
        return;
      }

      if (!isActiveSelectionRequest(requestId)) {
        return;
      }

      let resolvedSelection: PendingSelection;
      try {
        resolvedSelection = pendingSelectionFromResolvedSelection(
          rawSelection,
          backendDocumentId,
          resolved,
        );
      } catch (error) {
        if (!isPendingSelectionValidationError(error)) {
          throw error;
        }
        applyResolutionFailureFallback(error);
        return;
      }

      if (resolved.selection_expansion) {
        highlightOpenDocumentRegions(
          rawSelection.identity.viewerDocumentId,
          normalizeRegions(resolved.line_regions),
        );
      } else {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: rawSelection.identity.viewerDocumentId,
        });
      }

      setPendingSelection((current) => {
        if (!isActiveSelectionRequest(requestId)) {
          return current;
        }
        return resolvedSelection;
      });
    },
    [
      apiUrl,
      beginSelectionRequest,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      highlightOpenDocumentRegions,
      isActiveSelectionRequest,
      setPendingSelection,
      viewerDocumentsRef,
    ],
  );

  return {
    cancelPendingSelectionRequests,
    clearPendingSelectionForDocument,
    syncPendingSelection,
  };
}
