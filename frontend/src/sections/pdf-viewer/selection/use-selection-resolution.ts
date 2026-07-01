import {
  useCallback,
  useEffect,
  useRef,
  type Dispatch,
  type SetStateAction,
} from "react";
import { toast } from "sonner";

import { resolveDocumentSelection } from "@/lib/backend-api";
import type { PendingSelection } from "@/lib/chat-scope";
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
  selectionResolutionFailureOutcome,
  selectionResolutionSuccessOutcome,
  type SelectionResolutionOutcome,
} from "./selection-resolution-outcome";

type SelectionResolutionViewerIdentity = Pick<
  ViewerDocumentIdentityResolver,
  "backendDocumentIdForViewerId" | "openViewerDocumentIdForBackendId"
>;

interface UseSelectionResolutionOptions {
  apiUrl: string;
  clearPendingSelectionForDocument: (
    identity: SelectionDocumentIdentity,
  ) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  highlightOpenDocumentRegions: (
    documentId: string,
    regions: DrawableHighlightRegion[],
  ) => void;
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
  const activeSelectionRequestRef =
    useRef<ActiveSelectionRequest | null>(null);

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

  const applyResolutionOutcome = useCallback(
    (request: ActiveSelectionRequest, outcome: SelectionResolutionOutcome) => {
      if (!isCurrentRequest(request)) {
        return;
      }

      if (outcome.highlightRegions !== null) {
        highlightOpenDocumentRegions(
          request.identity.viewerDocumentId,
          outcome.highlightRegions,
        );
      } else {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: request.identity.viewerDocumentId,
        });
      }

      setPendingSelection(outcome.pendingSelection);
      if (outcome.fallbackError !== null) {
        logApiError("Selection resolution failed", outcome.fallbackError);
        toast.error("Selection resolution failed", {
          description:
            "Using raw PDF text because OCR or alignment is unavailable.",
        });
      }
      finishRequest(request);
    },
    [
      clearDocumentHighlights,
      finishRequest,
      highlightOpenDocumentRegions,
      isCurrentRequest,
      setPendingSelection,
    ],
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
  }, [
    cancelActiveRequest,
    isSelectionDocumentOpen,
    viewerState,
  ]);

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
          applyResolutionOutcome(
            request,
            selectionResolutionFailureOutcome(
              rawSelection,
              backendDocumentId,
              error,
            ),
          );
        }
        return;
      }

      if (!isCurrentRequest(request)) {
        return;
      }

      applyResolutionOutcome(
        request,
        selectionResolutionSuccessOutcome(
          rawSelection,
          backendDocumentId,
          resolved,
        ),
      );
    },
    [
      applyResolutionOutcome,
      apiUrl,
      clearDocumentHighlights,
      clearSelectionArtifacts,
      cancelActiveRequestForDocument,
      documentIdentityForViewerDocumentId,
      finishRequest,
      isCurrentRequest,
      setPendingSelection,
      startSelectionRequest,
      getViewerDocuments,
    ],
  );

  return {
    syncPendingSelection,
  };
}
