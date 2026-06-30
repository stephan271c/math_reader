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

interface ActiveSelectionResolution {
  apiUrl: string;
  controller: AbortController;
  identity: SelectionRequestIdentity;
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
  const apiUrlRef = useRef(apiUrl);
  const activeSelectionResolutionRef =
    useRef<ActiveSelectionResolution | null>(null);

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

  const isSelectionDocumentOpen = useCallback(
    (identity: SelectionRequestIdentity) => {
      const viewerDocumentOpen = viewerState.openDocumentIds.includes(
        identity.viewerDocumentId,
      );
      const backendDocumentOpen = identity.backendDocumentId
        ? openViewerDocumentIdForBackendId(
            viewerState,
            identity.backendDocumentId,
            {
              localUploadBackendDocumentIds:
                localUploadBackendDocumentIdsRef.current,
            },
          ) !== null
        : false;

      return viewerDocumentOpen || backendDocumentOpen;
    },
    [localUploadBackendDocumentIdsRef, viewerState],
  );

  const cancelActiveSelectionResolution = useCallback(() => {
    const activeResolution = activeSelectionResolutionRef.current;
    if (!activeResolution) {
      return;
    }
    activeResolution.controller.abort();
    activeSelectionResolutionRef.current = null;
  }, []);

  const cancelActiveSelectionResolutionForDocument = useCallback(
    (identity: SelectionRequestIdentity) => {
      const activeResolution = activeSelectionResolutionRef.current;
      if (
        activeResolution &&
        selectionRequestMatchesDocument(activeResolution.identity, identity)
      ) {
        cancelActiveSelectionResolution();
      }
    },
    [cancelActiveSelectionResolution],
  );

  const beginSelectionResolution = useCallback(
    (identity: SelectionRequestIdentity): ActiveSelectionResolution => {
      cancelActiveSelectionResolution();
      const operation = {
        apiUrl,
        controller: new AbortController(),
        identity,
      };
      activeSelectionResolutionRef.current = operation;
      return operation;
    },
    [apiUrl, cancelActiveSelectionResolution],
  );

  const isCurrentResolution = useCallback(
    (operation: ActiveSelectionResolution) =>
      activeSelectionResolutionRef.current === operation &&
      !operation.controller.signal.aborted &&
      isSelectionDocumentOpen(operation.identity),
    [isSelectionDocumentOpen],
  );

  useEffect(() => {
    if (apiUrlRef.current === apiUrl) {
      return;
    }
    apiUrlRef.current = apiUrl;
    cancelActiveSelectionResolution();
  }, [apiUrl, cancelActiveSelectionResolution]);

  useEffect(() => {
    const activeResolution = activeSelectionResolutionRef.current;
    if (!activeResolution) {
      return;
    }

    if (!isSelectionDocumentOpen(activeResolution.identity)) {
      cancelActiveSelectionResolution();
    }
  }, [
    cancelActiveSelectionResolution,
    isSelectionDocumentOpen,
    viewerState,
  ]);

  useEffect(
    () => () => {
      cancelActiveSelectionResolution();
    },
    [cancelActiveSelectionResolution],
  );

  const syncPendingSelection = useCallback(
    async ({ documentId, hasSelection, reader }: PdfSelectionChange) => {
      const identity = documentIdentityForViewerDocumentId(documentId);

      if (!hasSelection) {
        cancelActiveSelectionResolutionForDocument(identity);
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
        clearPendingSelectionForDocument(identity);
        return;
      }

      const operation = beginSelectionResolution(identity);

      if (!reader) {
        cancelActiveSelectionResolution();
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
        clearPendingSelectionForDocument(identity);
        return;
      }

      let formattedSelections: PdfFormattedSelection[];
      let textSegments: string[];
      try {
        formattedSelections = reader.getFormattedSelection();
        textSegments = await reader.getSelectedText();
      } catch {
        if (isCurrentResolution(operation)) {
          cancelActiveSelectionResolution();
          clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId: operation.identity.viewerDocumentId,
          });
          clearPendingSelectionForDocument(operation.identity);
        }
        return;
      }

      if (!isCurrentResolution(operation)) {
        return;
      }

      let rawSelection: PendingSelection | null;
      try {
        rawSelection = buildPendingSelectionFromEmbedPdf(
          operation.identity.viewerDocumentId,
          formattedSelections,
          textSegments,
          getViewerDocuments()[operation.identity.viewerDocumentId]?.name,
        );
      } catch {
        if (isCurrentResolution(operation)) {
          cancelActiveSelectionResolution();
          clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId: operation.identity.viewerDocumentId,
          });
          clearPendingSelectionForDocument(operation.identity);
        }
        return;
      }

      if (!rawSelection) {
        if (!isCurrentResolution(operation)) {
          return;
        }
        cancelActiveSelectionResolution();
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: operation.identity.viewerDocumentId,
        });
        clearPendingSelectionForDocument(operation.identity);
        return;
      }

      if (!isCurrentResolution(operation)) {
        return;
      }

      const backendDocumentId = operation.identity.backendDocumentId;
      if (!backendDocumentId) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: operation.identity.viewerDocumentId,
        });
        setPendingSelection((current) => {
          if (!isCurrentResolution(operation)) {
            return current;
          }
          return rawSelection;
        });
        return;
      }

      const applyResolutionFailureFallback = (error: unknown) => {
        if (!isCurrentResolution(operation)) {
          return;
        }

        logApiError("Selection resolution failed", error);
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: operation.identity.viewerDocumentId,
        });
        setPendingSelection((current) => {
          if (!isCurrentResolution(operation)) {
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
        resolved = await resolveDocumentSelection(
          operation.apiUrl,
          backendDocumentId,
          {
            pages: rawSelection.pages,
            text: rawSelection.text,
          },
          { signal: operation.controller.signal },
        );
      } catch (error) {
        if (!isCurrentResolution(operation)) {
          return;
        }
        applyResolutionFailureFallback(error);
        return;
      }

      if (!isCurrentResolution(operation)) {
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

      if (!isCurrentResolution(operation)) {
        return;
      }

      if (resolved.selection_expansion) {
        highlightOpenDocumentRegions(
          operation.identity.viewerDocumentId,
          normalizeRegions(resolved.line_regions),
        );
      } else {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: operation.identity.viewerDocumentId,
        });
      }

      setPendingSelection((current) => {
        if (!isCurrentResolution(operation)) {
          return current;
        }
        return resolvedSelection;
      });
    },
    [
      apiUrl,
      beginSelectionResolution,
      cancelActiveSelectionResolution,
      cancelActiveSelectionResolutionForDocument,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      documentIdentityForViewerDocumentId,
      highlightOpenDocumentRegions,
      isCurrentResolution,
      setPendingSelection,
      getViewerDocuments,
    ],
  );

  return {
    syncPendingSelection,
  };
}
