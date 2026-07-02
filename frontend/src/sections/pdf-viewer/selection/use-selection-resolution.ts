import {
  useCallback,
  useEffect,
  useRef,
  type Dispatch,
  type SetStateAction,
} from "react";
import { useMutation } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  resolveDocumentSelection,
  type ResolvedSelection,
} from "@/lib/backend-api";
import {
  isPendingSelectionValidationError,
  type PendingSelection,
} from "@/lib/chat-scope";
import { buildPendingSelectionFromEmbedPdf } from "@/lib/embedpdf-selection";
import { logApiError } from "@/lib/frontend-logger";
import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  selectionDocumentIdentityForViewerId,
  selectionDocumentIdentitiesMatch,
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

interface CurrentSelectionRequest {
  controller: AbortController;
  id: number;
}

interface ResolveSelectionMutationVariables {
  apiUrl: string;
  backendDocumentId: string;
  rawSelection: PendingSelection;
  signal: AbortSignal;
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
  const { mutateAsync: resolveSelection } = useMutation({
    mutationFn: ({
      apiUrl: requestApiUrl,
      backendDocumentId,
      rawSelection,
      signal,
    }: ResolveSelectionMutationVariables) =>
      resolveDocumentSelection(
        requestApiUrl,
        backendDocumentId,
        {
          pages: rawSelection.pages,
          text: rawSelection.text,
        },
        { signal },
      ),
    retry: false,
  });
  const currentRequestRef = useRef<CurrentSelectionRequest | null>(null);
  const currentRequestDocumentRef =
    useRef<SelectionDocumentIdentity | null>(null);
  const latestApiUrlRef = useRef(apiUrl);
  const latestViewerIdentityRef = useRef(viewerIdentity);
  const latestViewerStateRef = useRef(viewerState);
  const nextRequestIdRef = useRef(0);
  latestApiUrlRef.current = apiUrl;
  latestViewerIdentityRef.current = viewerIdentity;
  latestViewerStateRef.current = viewerState;

  const documentIdentityForViewerDocumentId = useCallback(
    (documentId: string): SelectionDocumentIdentity =>
      selectionDocumentIdentityForViewerId(documentId, viewerIdentity),
    [viewerIdentity],
  );

  const isSelectionDocumentOpen = useCallback(
    (identity: SelectionDocumentIdentity) => {
      const currentViewerState = latestViewerStateRef.current;
      const currentViewerIdentity = latestViewerIdentityRef.current;
      const viewerDocumentOpen = currentViewerState.openDocumentIds.includes(
        identity.viewerDocumentId,
      );
      const backendDocumentOpen = identity.backendDocumentId
        ? currentViewerIdentity.openViewerDocumentIdForBackendId(
            identity.backendDocumentId,
          ) !== null
        : false;

      return viewerDocumentOpen || backendDocumentOpen;
    },
    [],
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

  const abortCurrentRequest = useCallback(() => {
    const currentRequest = currentRequestRef.current;
    if (!currentRequest) {
      return;
    }
    currentRequest.controller.abort();
    currentRequestRef.current = null;
    currentRequestDocumentRef.current = null;
  }, []);

  useEffect(() => {
    abortCurrentRequest();
  }, [apiUrl, abortCurrentRequest]);

  useEffect(() => {
    const currentRequestDocument = currentRequestDocumentRef.current;
    if (!currentRequestRef.current || !currentRequestDocument) {
      return;
    }

    if (!isSelectionDocumentOpen(currentRequestDocument)) {
      abortCurrentRequest();
    }
  }, [abortCurrentRequest, isSelectionDocumentOpen, viewerState]);

  useEffect(
    () => () => {
      abortCurrentRequest();
    },
    [abortCurrentRequest],
  );

  const syncPendingSelection = useCallback(
    async ({ documentId, hasSelection, reader }: PdfSelectionChange) => {
      const identity = documentIdentityForViewerDocumentId(documentId);

      if (!hasSelection) {
        const currentRequestDocument = currentRequestDocumentRef.current;
        if (
          currentRequestRef.current &&
          currentRequestDocument &&
          selectionDocumentIdentitiesMatch(currentRequestDocument, identity)
        ) {
          abortCurrentRequest();
        }
        clearSelectionArtifacts(identity);
        return;
      }

      abortCurrentRequest();
      const requestId = nextRequestIdRef.current + 1;
      const controller = new AbortController();
      nextRequestIdRef.current = requestId;
      currentRequestRef.current = { controller, id: requestId };
      currentRequestDocumentRef.current = identity;
      const isStale = () => {
        const currentRequest = currentRequestRef.current;
        const currentRequestDocument = currentRequestDocumentRef.current;
        return (
          currentRequest?.id !== requestId ||
          currentRequest.controller !== controller ||
          !currentRequestDocument ||
          !selectionDocumentIdentitiesMatch(currentRequestDocument, identity) ||
          latestApiUrlRef.current !== apiUrl ||
          !isSelectionDocumentOpen(identity)
        );
      };
      const releaseIfCurrent = () => {
        if (
          currentRequestRef.current?.id === requestId &&
          currentRequestRef.current.controller === controller
        ) {
          currentRequestRef.current = null;
          currentRequestDocumentRef.current = null;
        }
      };

      if (!reader) {
        clearSelectionArtifacts(identity);
        releaseIfCurrent();
        return;
      }

      let formattedSelections: PdfFormattedSelection[];
      let textSegments: string[];
      try {
        formattedSelections = reader.getFormattedSelection();
        textSegments = await reader.getSelectedText();
      } catch {
        if (!isStale()) {
          clearSelectionArtifacts(identity);
          releaseIfCurrent();
        }
        return;
      }

      if (isStale()) {
        return;
      }

      let rawSelection: PendingSelection | null;
      try {
        rawSelection = buildPendingSelectionFromEmbedPdf(
          identity.viewerDocumentId,
          formattedSelections,
          textSegments,
          getViewerDocuments()[identity.viewerDocumentId]?.name,
        );
      } catch {
        clearSelectionArtifacts(identity);
        releaseIfCurrent();
        return;
      }

      if (!rawSelection) {
        clearSelectionArtifacts(identity);
        releaseIfCurrent();
        return;
      }

      const backendDocumentId = identity.backendDocumentId;
      if (!backendDocumentId) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
        setPendingSelection(rawSelection);
        releaseIfCurrent();
        return;
      }

      const publishFallback = (error: unknown) => {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
        setPendingSelection(
          fallbackSelectionData(rawSelection, backendDocumentId),
        );
        logApiError("Selection resolution failed", error);
        toast.error("Selection resolution failed", {
          description: FALLBACK_TOAST_DESCRIPTION,
        });
      };

      let resolved: ResolvedSelection;
      try {
        resolved = await resolveSelection({
          apiUrl,
          backendDocumentId,
          rawSelection,
          signal: controller.signal,
        });
      } catch (error) {
        if (!isStale()) {
          publishFallback(error);
          releaseIfCurrent();
        }
        return;
      }

      if (isStale()) {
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
          releaseIfCurrent();
          throw error;
        }
        publishFallback(error);
        releaseIfCurrent();
        return;
      }

      if (resolvedData.expansionHighlightRegions !== null) {
        let highlighted: boolean;
        try {
          highlighted = highlightOpenDocumentRegions(
            identity.viewerDocumentId,
            resolvedData.expansionHighlightRegions,
          );
        } catch {
          if (!isStale()) {
            toast.error("PDF annotations are still initializing.");
            releaseIfCurrent();
          }
          return;
        }
        if (!highlighted) {
          setPendingSelection(
            fallbackSelectionData(rawSelection, backendDocumentId),
          );
          toast.error("PDF annotations are still initializing.");
          releaseIfCurrent();
          return;
        }
      } else {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
      }

      setPendingSelection(resolvedData.pendingSelection);
      releaseIfCurrent();
    },
    [
      apiUrl,
      abortCurrentRequest,
      clearDocumentHighlights,
      clearSelectionArtifacts,
      documentIdentityForViewerDocumentId,
      highlightOpenDocumentRegions,
      isSelectionDocumentOpen,
      resolveSelection,
      setPendingSelection,
      getViewerDocuments,
    ],
  );

  return {
    syncPendingSelection,
  };
}
