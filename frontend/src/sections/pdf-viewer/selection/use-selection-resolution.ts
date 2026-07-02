import {
  useCallback,
  useEffect,
  useRef,
  type Dispatch,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import { resolveDocumentSelection } from "@/lib/backend-api";
import {
  isPendingSelectionValidationError,
  type PendingSelection,
} from "@/lib/chat-scope";
import { buildPendingSelectionFromEmbedPdf } from "@/lib/embedpdf-selection";
import { logApiError } from "@/lib/frontend-logger";
import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  selectionDocumentIdentitiesMatch,
  selectionDocumentIdentityForViewerId,
  type SelectionDocumentIdentity,
} from "@/lib/selection-document-identity";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type {
  PdfFormattedSelection,
  PdfSelectionChange,
} from "@/sections/pdf-viewer/adapter/types";
import {
  fallbackSelectionData,
  resolvedSelectionData,
} from "./selection-resolution-outcome";

const FALLBACK_TOAST_DESCRIPTION =
  "Using raw PDF text because OCR or alignment is unavailable.";

type SelectionResolutionViewerIdentity = Pick<
  ViewerDocumentIdentityResolver,
  "backendDocumentIdForViewerId" | "openViewerDocumentIdForBackendId"
>;

interface UseSelectionResolutionOptions {
  apiUrl: string;
  clearPendingSelectionForDocument: (
    identity: SelectionDocumentIdentity,
  ) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => boolean;
  highlightOpenDocumentRegions: (
    documentId: string,
    regions: DrawableHighlightRegion[],
  ) => boolean;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  viewerState: ViewerState;
  getViewerDocuments: () => ViewerState["documents"];
  viewerIdentity: SelectionResolutionViewerIdentity;
}

interface ActiveSelectionRequest {
  controller: AbortController;
  identity: SelectionDocumentIdentity;
}

export function useSelectionResolution({
  apiUrl,
  clearPendingSelectionForDocument,
  clearDocumentHighlights,
  highlightOpenDocumentRegions,
  setPendingSelection,
  getViewerDocuments,
  viewerIdentity,
  viewerState,
}: UseSelectionResolutionOptions) {
  const activeSelectionRequestRef = useRef<ActiveSelectionRequest | null>(null);

  const documentIdentityForViewerDocumentId = useCallback(
    (documentId: string): SelectionDocumentIdentity =>
      selectionDocumentIdentityForViewerId(documentId, viewerIdentity),
    [viewerIdentity],
  );

  const isSelectionDocumentOpen = useCallback(
    (identity: SelectionDocumentIdentity) => {
      const viewerDocumentOpen = viewerState.openDocumentIds.includes(
        identity.viewerDocumentId,
      );
      const backendDocumentOpen = identity.backendDocumentId
        ? viewerIdentity.openViewerDocumentIdForBackendId(
            identity.backendDocumentId,
          ) !== null
        : false;

      return viewerDocumentOpen || backendDocumentOpen;
    },
    [viewerIdentity, viewerState],
  );

  const clearSelectionArtifacts = useCallback(
    (identity: SelectionDocumentIdentity) => {
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: identity.viewerDocumentId,
      });
      clearPendingSelectionForDocument(identity);
    },
    [clearDocumentHighlights, clearPendingSelectionForDocument],
  );

  const cancelActiveRequest = useCallback(() => {
    const activeRequest = activeSelectionRequestRef.current;
    if (!activeRequest) {
      return;
    }
    activeRequest.controller.abort();
    activeSelectionRequestRef.current = null;
  }, []);

  const cancelActiveRequestForDocument = useCallback(
    (identity: SelectionDocumentIdentity) => {
      const activeRequest = activeSelectionRequestRef.current;
      if (
        activeRequest &&
        selectionDocumentIdentitiesMatch(activeRequest.identity, identity)
      ) {
        cancelActiveRequest();
      }
    },
    [cancelActiveRequest],
  );

  const startSelectionRequest = useCallback(
    (identity: SelectionDocumentIdentity): ActiveSelectionRequest => {
      cancelActiveRequest();
      const request = {
        controller: new AbortController(),
        identity,
      };
      activeSelectionRequestRef.current = request;
      return request;
    },
    [cancelActiveRequest],
  );

  const isCurrentRequest = useCallback(
    (request: ActiveSelectionRequest) =>
      activeSelectionRequestRef.current === request &&
      isSelectionDocumentOpen(request.identity),
    [isSelectionDocumentOpen],
  );

  const finishRequest = useCallback((request: ActiveSelectionRequest) => {
    if (activeSelectionRequestRef.current === request) {
      activeSelectionRequestRef.current = null;
    }
  }, []);

  const publishFallbackSelection = useCallback(
    (
      request: ActiveSelectionRequest,
      pendingSelection: PendingSelection,
      error: unknown,
    ) => {
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: request.identity.viewerDocumentId,
      });
      setPendingSelection(pendingSelection);
      logApiError("Selection resolution failed", error);
      toast.error("Selection resolution failed", {
        description: FALLBACK_TOAST_DESCRIPTION,
      });
      finishRequest(request);
    },
    [clearDocumentHighlights, finishRequest, setPendingSelection],
  );

  useEffect(() => {
    cancelActiveRequest();
  }, [apiUrl, cancelActiveRequest]);

  useEffect(() => {
    const activeRequest = activeSelectionRequestRef.current;
    if (!activeRequest) {
      return;
    }

    if (!isSelectionDocumentOpen(activeRequest.identity)) {
      cancelActiveRequest();
    }
  }, [cancelActiveRequest, isSelectionDocumentOpen, viewerState]);

  useEffect(
    () => () => {
      cancelActiveRequest();
    },
    [cancelActiveRequest],
  );

  const syncPendingSelection = useCallback(
    async ({ documentId, hasSelection, reader }: PdfSelectionChange) => {
      const identity = documentIdentityForViewerDocumentId(documentId);

      if (!hasSelection) {
        cancelActiveRequestForDocument(identity);
        clearSelectionArtifacts(identity);
        return;
      }

      const request = startSelectionRequest(identity);

      if (!reader) {
        clearSelectionArtifacts(identity);
        finishRequest(request);
        return;
      }

      let formattedSelections: PdfFormattedSelection[];
      let textSegments: string[];
      try {
        formattedSelections = reader.getFormattedSelection();
        textSegments = await reader.getSelectedText();
      } catch {
        if (isCurrentRequest(request)) {
          clearSelectionArtifacts(request.identity);
          finishRequest(request);
        }
        return;
      }

      if (!isCurrentRequest(request)) {
        return;
      }

      let rawSelection: PendingSelection | null;
      try {
        rawSelection = buildPendingSelectionFromEmbedPdf(
          request.identity.viewerDocumentId,
          formattedSelections,
          textSegments,
          getViewerDocuments()[request.identity.viewerDocumentId]?.name,
        );
      } catch {
        clearSelectionArtifacts(request.identity);
        finishRequest(request);
        return;
      }

      if (!rawSelection) {
        clearSelectionArtifacts(request.identity);
        finishRequest(request);
        return;
      }

      const backendDocumentId = request.identity.backendDocumentId;
      if (!backendDocumentId) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: request.identity.viewerDocumentId,
        });
        setPendingSelection(rawSelection);
        finishRequest(request);
        return;
      }

      let resolved: Awaited<ReturnType<typeof resolveDocumentSelection>>;
      try {
        resolved = await resolveDocumentSelection(
          apiUrl,
          backendDocumentId,
          {
            pages: rawSelection.pages,
            text: rawSelection.text,
          },
          { signal: request.controller.signal },
        );
      } catch (error) {
        if (isCurrentRequest(request)) {
          publishFallbackSelection(
            request,
            fallbackSelectionData(rawSelection, backendDocumentId),
            error,
          );
        }
        return;
      }

      if (!isCurrentRequest(request)) {
        return;
      }

      let resolvedData: ReturnType<typeof resolvedSelectionData>;
      try {
        resolvedData = resolvedSelectionData(
          rawSelection,
          backendDocumentId,
          resolved,
        );
      } catch (error) {
        if (!isPendingSelectionValidationError(error)) {
          throw error;
        }
        publishFallbackSelection(
          request,
          fallbackSelectionData(rawSelection, backendDocumentId),
          error,
        );
        return;
      }

      if (resolvedData.expansionHighlightRegions !== null) {
        const highlighted = highlightOpenDocumentRegions(
          request.identity.viewerDocumentId,
          resolvedData.expansionHighlightRegions,
        );
        if (!highlighted) {
          setPendingSelection(
            fallbackSelectionData(rawSelection, backendDocumentId),
          );
          toast.error("PDF annotations are still initializing.");
          finishRequest(request);
          return;
        }
      } else {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: request.identity.viewerDocumentId,
        });
      }

      setPendingSelection(resolvedData.pendingSelection);
      finishRequest(request);
    },
    [
      apiUrl,
      clearDocumentHighlights,
      clearSelectionArtifacts,
      cancelActiveRequestForDocument,
      documentIdentityForViewerDocumentId,
      finishRequest,
      highlightOpenDocumentRegions,
      isCurrentRequest,
      publishFallbackSelection,
      setPendingSelection,
      startSelectionRequest,
      getViewerDocuments,
    ],
  );

  return {
    syncPendingSelection,
  };
}
