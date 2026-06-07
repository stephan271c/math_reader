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
import type { EmbedPdfSelectionCapability } from "./embedpdf-capabilities";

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

  const cancelPendingSelectionRequests = useCallback(() => {
    selectionRequestRef.current += 1;
  }, []);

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

      const requestId = selectionRequestRef.current + 1;
      selectionRequestRef.current = requestId;

      try {
        const scope = capability.forDocument(documentId);
        const formattedSelections = scope.getFormattedSelection();
        const textSegments = await scope.getSelectedText().toPromise();

        if (selectionRequestRef.current !== requestId) {
          return;
        }

        const rawSelection = buildPendingSelectionFromEmbedPdf(
          documentId,
          formattedSelections,
          textSegments,
          viewerDocumentsRef.current[documentId]?.name,
        );

        if (!rawSelection) {
          clearPendingSelectionForDocument(documentId);
          return;
        }

        const resolvedDocId = idMapRef.current.get(documentId) ?? documentId;

        try {
          const resolved = await resolveDocumentSelection(
            apiUrl,
            resolvedDocId,
            {
              pages: rawSelection.pages,
              text: rawSelection.text,
            },
          );

          if (selectionRequestRef.current !== requestId) {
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
            if (selectionRequestRef.current !== requestId) {
              return current;
            }
            return pendingSelectionFromResolvedSelection(
              rawSelection,
              resolvedDocId,
              resolved,
            );
          });
        } catch (error) {
          if (selectionRequestRef.current !== requestId) {
            return;
          }
          logApiError("Selection resolution failed", error);
          clearDocumentHighlights(rawSelection.document_id);
          setPendingSelection((current) => {
            if (selectionRequestRef.current !== requestId) {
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
        }
      } catch {
        if (selectionRequestRef.current !== requestId) {
          return;
        }
        clearPendingSelectionForDocument(documentId);
      }
    },
    [
      apiUrl,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      highlightOpenDocumentRegions,
      idMapRef,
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
