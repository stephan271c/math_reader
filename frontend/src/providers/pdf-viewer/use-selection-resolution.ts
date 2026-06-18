import {
  useCallback,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import { resolveDocumentSelection } from "@/lib/backend-api";
import type { PendingSelection } from "@/lib/chat-scope";
import {
  buildPendingSelectionFromEmbedPdf,
  pendingSelectionFromResolutionFailure,
  pendingSelectionFromResolvedSelection,
} from "@/lib/embedpdf-selection";
import { logApiError } from "@/lib/frontend-logger";
import { normalizeRegions, type RegionGeometry } from "@/lib/pdf-highlights";
import {
  viewerDocumentIdMatches,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type {
  EmbedPdfFormattedSelection,
  EmbedPdfSelectionCapability,
} from "./embedpdf-capabilities";

interface UseSelectionResolutionOptions {
  apiUrl: string;
  clearDocumentHighlights: (documentId?: string) => void;
  highlightOpenDocumentRegions: (
    documentId: string,
    regions: RegionGeometry[],
  ) => void;
  idMapRef: RefObject<Map<string, string>>;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

export function useSelectionResolution({
  apiUrl,
  clearDocumentHighlights,
  highlightOpenDocumentRegions,
  idMapRef,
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
    (documentId: string) => {
      cancelPendingSelectionRequests();
      clearDocumentHighlights(documentId);
      setPendingSelection((current) =>
        current &&
        viewerDocumentIdMatches(
          current.document_id,
          documentId,
          idMapRef.current,
        )
          ? null
          : current,
      );
    },
    [
      cancelPendingSelectionRequests,
      clearDocumentHighlights,
      idMapRef,
      setPendingSelection,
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

      const resolvedDocId = idMapRef.current.get(documentId) ?? documentId;
      let resolved: Awaited<ReturnType<typeof resolveDocumentSelection>>;
      try {
        resolved = await resolveDocumentSelection(apiUrl, resolvedDocId, {
          pages: rawSelection.pages,
          text: rawSelection.text,
        });
      } catch (error) {
        if (!isActiveSelectionRequest(requestId)) {
          return;
        }

        logApiError("Selection resolution failed", error);
        clearDocumentHighlights(rawSelection.document_id);
        setPendingSelection((current) => {
          if (!isActiveSelectionRequest(requestId)) {
            return current;
          }
          return pendingSelectionFromResolutionFailure(
            rawSelection,
            resolvedDocId,
          );
        });
        toast.error("Selection resolution failed", {
          description:
            "Using raw PDF text because OCR or alignment is unavailable.",
        });
        return;
      }

      if (!isActiveSelectionRequest(requestId)) {
        return;
      }

      if (resolved.selection_expansion) {
        highlightOpenDocumentRegions(
          rawSelection.document_id,
          normalizeRegions(resolved.line_regions),
        );
      } else {
        clearDocumentHighlights(rawSelection.document_id);
      }

      setPendingSelection((current) => {
        if (!isActiveSelectionRequest(requestId)) {
          return current;
        }
        return pendingSelectionFromResolvedSelection(
          rawSelection,
          resolvedDocId,
          resolved,
        );
      });
    },
    [
      apiUrl,
      beginSelectionRequest,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      highlightOpenDocumentRegions,
      idMapRef,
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
