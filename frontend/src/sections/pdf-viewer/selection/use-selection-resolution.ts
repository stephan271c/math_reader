import {
  useCallback,
  useEffect,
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
  openViewerDocumentIdForBackendId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ClearPendingSelectionDocumentIdentity } from "@/providers/selection";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type {
  PdfFormattedSelection,
  PdfSelectionChange,
} from "@/sections/pdf-viewer/adapter/types";

const EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF = {
  current: {},
} satisfies RefObject<Record<string, string>>;

interface UseSelectionResolutionOptions {
  apiUrl: string;
  clearPendingSelectionForDocument: (
    identity: ClearPendingSelectionDocumentIdentity,
  ) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  highlightOpenDocumentRegions: (
    documentId: string,
    regions: DrawableHighlightRegion[],
  ) => void;
  localUploadBackendDocumentIdsRef?: RefObject<Record<string, string>>;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  viewerState: ViewerState;
  getViewerDocuments: () => ViewerState["documents"];
}

interface SelectionRequestIdentity {
  backendDocumentId: string | null;
  viewerDocumentId: string;
}

function normalizedText(value: unknown): string | null {
  return typeof value === "string" && value.trim().length > 0
    ? value.trim()
    : null;
}

function selectionRequestMatchesDocument(
  request: SelectionRequestIdentity,
  target: SelectionRequestIdentity,
): boolean {
  if (
    target.viewerDocumentId &&
    request.viewerDocumentId === target.viewerDocumentId
  ) {
    return true;
  }

  return Boolean(
    target.backendDocumentId &&
    request.backendDocumentId === target.backendDocumentId,
  );
}

export function useSelectionResolution({
  apiUrl,
  clearPendingSelectionForDocument,
  clearDocumentHighlights,
  highlightOpenDocumentRegions,
  localUploadBackendDocumentIdsRef = EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF,
  setPendingSelection,
  getViewerDocuments,
  viewerState,
}: UseSelectionResolutionOptions) {
  const selectionRequestRef = useRef(0);
  const apiUrlRef = useRef(apiUrl);
  const activeSelectionRequestRef = useRef<
    (SelectionRequestIdentity & { requestId: number }) | null
  >(null);

  const documentIdentityForViewerDocumentId = useCallback(
    (documentId: string): SelectionRequestIdentity => {
      const viewerDocumentId = normalizedText(documentId);

      return {
        backendDocumentId: viewerDocumentId
          ? backendDocumentIdForViewerId(
              { documents: getViewerDocuments() },
              viewerDocumentId,
              {
                localUploadBackendDocumentIds:
                  localUploadBackendDocumentIdsRef.current,
              },
            )
          : null,
        viewerDocumentId: viewerDocumentId ?? documentId,
      };
    },
    [localUploadBackendDocumentIdsRef, getViewerDocuments],
  );

  const beginSelectionRequest = useCallback(
    (identity: SelectionRequestIdentity) => {
      const requestId = selectionRequestRef.current + 1;
      selectionRequestRef.current = requestId;
      activeSelectionRequestRef.current = { requestId, ...identity };
      return requestId;
    },
    [],
  );

  const updateActiveSelectionRequestIdentity = useCallback(
    (requestId: number, identity: SelectionRequestIdentity) => {
      const activeRequest = activeSelectionRequestRef.current;
      if (
        selectionRequestRef.current !== requestId ||
        !activeRequest ||
        activeRequest.requestId !== requestId
      ) {
        return;
      }

      activeSelectionRequestRef.current = { requestId, ...identity };
    },
    [],
  );

  const cancelPendingSelectionRequests = useCallback(() => {
    activeSelectionRequestRef.current = null;
    selectionRequestRef.current += 1;
  }, []);

  const cancelPendingSelectionRequestForDocument = useCallback(
    (identity: SelectionRequestIdentity) => {
      const activeRequest = activeSelectionRequestRef.current;
      if (
        activeRequest &&
        selectionRequestMatchesDocument(activeRequest, identity)
      ) {
        cancelPendingSelectionRequests();
      }
    },
    [cancelPendingSelectionRequests],
  );

  useEffect(() => {
    if (apiUrlRef.current === apiUrl) {
      return;
    }
    apiUrlRef.current = apiUrl;
    cancelPendingSelectionRequests();
  }, [apiUrl, cancelPendingSelectionRequests]);

  useEffect(() => {
    const activeRequest = activeSelectionRequestRef.current;
    if (!activeRequest) {
      return;
    }

    const viewerDocumentOpen = viewerState.openDocumentIds.includes(
      activeRequest.viewerDocumentId,
    );
    const backendDocumentOpen = activeRequest.backendDocumentId
      ? openViewerDocumentIdForBackendId(
          viewerState,
          activeRequest.backendDocumentId,
          {
            localUploadBackendDocumentIds:
              localUploadBackendDocumentIdsRef.current,
          },
        ) !== null
      : false;
    if (!viewerDocumentOpen && !backendDocumentOpen) {
      cancelPendingSelectionRequests();
    }
  }, [
    cancelPendingSelectionRequests,
    localUploadBackendDocumentIdsRef,
    viewerState,
  ]);

  useEffect(
    () => () => {
      cancelPendingSelectionRequests();
    },
    [cancelPendingSelectionRequests],
  );

  const identityForActiveSelectionRequest = useCallback(
    (
      requestId: number,
      fallbackViewerDocumentId: string,
    ): SelectionRequestIdentity => {
      const activeRequest = activeSelectionRequestRef.current;
      if (activeRequest?.requestId === requestId) {
        return {
          backendDocumentId: activeRequest.backendDocumentId,
          viewerDocumentId: activeRequest.viewerDocumentId,
        };
      }

      return documentIdentityForViewerDocumentId(fallbackViewerDocumentId);
    },
    [documentIdentityForViewerDocumentId],
  );

  const beginActiveSelectionRequest = useCallback(
    (documentId: string) => {
      return beginSelectionRequest(
        documentIdentityForViewerDocumentId(documentId),
      );
    },
    [beginSelectionRequest, documentIdentityForViewerDocumentId],
  );

  const isActiveSelectionRequest = useCallback(
    (requestId: number) => selectionRequestRef.current === requestId,
    [],
  );

  const syncPendingSelection = useCallback(
    async ({ documentId, hasSelection, reader }: PdfSelectionChange) => {
      if (!hasSelection) {
        const identity = documentIdentityForViewerDocumentId(documentId);
        cancelPendingSelectionRequestForDocument(identity);
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
        clearPendingSelectionForDocument(identity);
        return;
      }

      const requestId = beginActiveSelectionRequest(documentId);

      if (!reader) {
        cancelPendingSelectionRequests();
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: documentId,
        });
        clearPendingSelectionForDocument(
          documentIdentityForViewerDocumentId(documentId),
        );
        return;
      }

      let formattedSelections: PdfFormattedSelection[];
      let textSegments: string[];
      try {
        formattedSelections = reader.getFormattedSelection();
        textSegments = await reader.getSelectedText();
      } catch {
        if (isActiveSelectionRequest(requestId)) {
          const identity = identityForActiveSelectionRequest(
            requestId,
            documentId,
          );
          cancelPendingSelectionRequests();
          clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId: identity.viewerDocumentId,
          });
          clearPendingSelectionForDocument(identity);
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
          getViewerDocuments()[documentId]?.name,
        );
      } catch {
        if (isActiveSelectionRequest(requestId)) {
          const identity = identityForActiveSelectionRequest(
            requestId,
            documentId,
          );
          cancelPendingSelectionRequests();
          clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId: identity.viewerDocumentId,
          });
          clearPendingSelectionForDocument(identity);
        }
        return;
      }

      if (!rawSelection) {
        const identity = identityForActiveSelectionRequest(
          requestId,
          documentId,
        );
        cancelPendingSelectionRequests();
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
        clearPendingSelectionForDocument(identity);
        return;
      }

      const backendDocumentId = backendDocumentIdForViewerId(
        { documents: getViewerDocuments() },
        documentId,
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      );
      updateActiveSelectionRequestIdentity(requestId, {
        backendDocumentId,
        viewerDocumentId: rawSelection.identity.viewerDocumentId,
      });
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
      beginActiveSelectionRequest,
      cancelPendingSelectionRequestForDocument,
      cancelPendingSelectionRequests,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      documentIdentityForViewerDocumentId,
      highlightOpenDocumentRegions,
      identityForActiveSelectionRequest,
      isActiveSelectionRequest,
      localUploadBackendDocumentIdsRef,
      setPendingSelection,
      updateActiveSelectionRequestIdentity,
      getViewerDocuments,
    ],
  );

  return {
    cancelPendingSelectionRequestForDocument,
    cancelPendingSelectionRequests,
    syncPendingSelection,
  };
}
