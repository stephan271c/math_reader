import {
  useCallback,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import {
  resolveDocumentSelection,
  type ResolvedSelection,
} from "@/lib/backend-api";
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

type ViewerSelectionCapture =
  | {
      status: "captured";
      formattedSelections: EmbedPdfFormattedSelection[];
      textSegments: string[];
    }
  | { status: "invalid-viewer-selection" };

type BackendSelectionResolution =
  | { status: "resolved"; resolved: ResolvedSelection }
  | { status: "backend-resolution-failed"; error: unknown };

async function captureViewerSelection(
  capability: EmbedPdfSelectionCapability,
  documentId: string,
): Promise<ViewerSelectionCapture> {
  try {
    const scope = capability.forDocument(documentId);
    const formattedSelections = scope.getFormattedSelection();
    const textSegments = await scope.getSelectedText().toPromise();
    return {
      formattedSelections,
      status: "captured",
      textSegments,
    };
  } catch {
    return { status: "invalid-viewer-selection" };
  }
}

async function resolveBackendSelection(
  apiUrl: string,
  resolvedDocId: string,
  rawSelection: PendingSelection,
): Promise<BackendSelectionResolution> {
  try {
    return {
      resolved: await resolveDocumentSelection(apiUrl, resolvedDocId, {
        pages: rawSelection.pages,
        text: rawSelection.text,
      }),
      status: "resolved",
    };
  } catch (error) {
    return {
      error,
      status: "backend-resolution-failed",
    };
  }
}

function buildRawPendingSelection(
  documentId: string,
  capturedSelection: Extract<ViewerSelectionCapture, { status: "captured" }>,
  documentTitle?: string | null,
): PendingSelection | null {
  try {
    return buildPendingSelectionFromEmbedPdf(
      documentId,
      capturedSelection.formattedSelections,
      capturedSelection.textSegments,
      documentTitle,
    );
  } catch {
    return null;
  }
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

  const clearInvalidViewerSelectionForActiveRequest = useCallback(
    (requestId: number, documentId: string) => {
      if (!isActiveSelectionRequest(requestId)) {
        return;
      }
      clearPendingSelectionForDocument(documentId);
    },
    [clearPendingSelectionForDocument, isActiveSelectionRequest],
  );

  const applyResolvedSelectionForActiveRequest = useCallback(
    (
      requestId: number,
      rawSelection: PendingSelection,
      resolvedDocId: string,
      resolved: ResolvedSelection,
    ) => {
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
      clearDocumentHighlights,
      highlightOpenDocumentRegions,
      isActiveSelectionRequest,
      setPendingSelection,
    ],
  );

  const applyRawFallbackAfterBackendFailureForActiveRequest = useCallback(
    (
      requestId: number,
      rawSelection: PendingSelection,
      resolvedDocId: string,
      error: unknown,
    ) => {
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
    },
    [
      clearDocumentHighlights,
      isActiveSelectionRequest,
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
      const capturedSelection = await captureViewerSelection(
        capability,
        documentId,
      );

      if (!isActiveSelectionRequest(requestId)) {
        return;
      }

      if (capturedSelection.status === "invalid-viewer-selection") {
        clearInvalidViewerSelectionForActiveRequest(requestId, documentId);
        return;
      }

      const rawSelection = buildRawPendingSelection(
        documentId,
        capturedSelection,
        viewerDocumentsRef.current[documentId]?.name,
      );

      if (!rawSelection) {
        clearInvalidViewerSelectionForActiveRequest(requestId, documentId);
        return;
      }

      const resolvedDocId = idMapRef.current.get(documentId) ?? documentId;
      const backendResolution = await resolveBackendSelection(
        apiUrl,
        resolvedDocId,
        rawSelection,
      );

      if (!isActiveSelectionRequest(requestId)) {
        return;
      }

      if (backendResolution.status === "resolved") {
        applyResolvedSelectionForActiveRequest(
          requestId,
          rawSelection,
          resolvedDocId,
          backendResolution.resolved,
        );
        return;
      }

      applyRawFallbackAfterBackendFailureForActiveRequest(
        requestId,
        rawSelection,
        resolvedDocId,
        backendResolution.error,
      );
    },
    [
      apiUrl,
      applyRawFallbackAfterBackendFailureForActiveRequest,
      applyResolvedSelectionForActiveRequest,
      beginSelectionRequest,
      clearInvalidViewerSelectionForActiveRequest,
      clearPendingSelectionForDocument,
      idMapRef,
      isActiveSelectionRequest,
      viewerDocumentsRef,
    ],
  );

  return {
    cancelPendingSelectionRequests,
    clearPendingSelectionForDocument,
    syncPendingSelection,
  };
}
