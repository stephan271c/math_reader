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
import {
  activeSelectionResolutionIdentity,
  activeSelectionResolutionMatchesIdentity,
  activeSelectionResolutionRequest,
  cancelSelectionResolutionRequest,
  createSelectionResolutionLifecycle,
  releaseSelectionResolutionRequest,
  selectionResolutionRequestIsCurrent,
  startSelectionResolutionRequest,
  transitionSelectionResolutionPhase,
  type ActiveSelectionResolutionPhase,
} from "./selection-resolution-lifecycle";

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
  const selectionLifecycleRef = useRef(createSelectionResolutionLifecycle());
  const latestApiUrlRef = useRef(apiUrl);
  const latestViewerIdentityRef = useRef(viewerIdentity);
  const latestViewerStateRef = useRef(viewerState);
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
    const currentRequest = activeSelectionResolutionRequest(
      selectionLifecycleRef.current,
    );
    if (!currentRequest) {
      return;
    }
    currentRequest.controller.abort();
    selectionLifecycleRef.current = cancelSelectionResolutionRequest(
      selectionLifecycleRef.current,
      currentRequest,
    );
  }, []);

  useEffect(() => {
    abortCurrentRequest();
  }, [apiUrl, abortCurrentRequest]);

  useEffect(() => {
    const currentRequestDocument = activeSelectionResolutionIdentity(
      selectionLifecycleRef.current,
    );
    if (!currentRequestDocument) {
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
        if (
          activeSelectionResolutionMatchesIdentity(
            selectionLifecycleRef.current,
            identity,
          )
        ) {
          abortCurrentRequest();
        }
        clearSelectionArtifacts(identity);
        return;
      }

      abortCurrentRequest();
      const controller = new AbortController();
      const started = startSelectionResolutionRequest(
        selectionLifecycleRef.current,
        {
          apiUrl,
          controller,
          identity,
        },
      );
      selectionLifecycleRef.current = started.lifecycle;
      const request = started.request;
      const isCurrentRequest = () =>
        selectionResolutionRequestIsCurrent(
          selectionLifecycleRef.current,
          request,
          {
            isSelectionDocumentOpen,
            latestApiUrl: latestApiUrlRef.current,
          },
        );
      const releaseIfCurrent = () => {
        selectionLifecycleRef.current = releaseSelectionResolutionRequest(
          selectionLifecycleRef.current,
          request,
        );
      };
      const setCurrentPhase = (phase: ActiveSelectionResolutionPhase) => {
        selectionLifecycleRef.current = transitionSelectionResolutionPhase(
          selectionLifecycleRef.current,
          request,
          phase,
        );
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
        if (isCurrentRequest()) {
          clearSelectionArtifacts(identity);
          releaseIfCurrent();
        }
        return;
      }

      if (!isCurrentRequest()) {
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
        setCurrentPhase("publishing-resolved");
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId: identity.viewerDocumentId,
        });
        setPendingSelection(rawSelection);
        releaseIfCurrent();
        return;
      }

      const publishFallback = (error: unknown) => {
        setCurrentPhase("publishing-fallback");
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
        setCurrentPhase("resolving-backend");
        resolved = await resolveSelection({
          apiUrl,
          backendDocumentId,
          rawSelection,
          signal: request.controller.signal,
        });
      } catch (error) {
        if (isCurrentRequest()) {
          publishFallback(error);
          releaseIfCurrent();
        }
        return;
      }

      if (!isCurrentRequest()) {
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
          if (isCurrentRequest()) {
            setCurrentPhase("failed-highlight");
            toast.error("PDF annotations are still initializing.");
            releaseIfCurrent();
          }
          return;
        }
        if (!highlighted) {
          setCurrentPhase("failed-highlight");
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

      setCurrentPhase("publishing-resolved");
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
