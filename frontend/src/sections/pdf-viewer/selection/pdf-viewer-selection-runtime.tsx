"use client";

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { toast } from "sonner";

import { resolveDocumentSelection } from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { useSelection } from "@/providers/selection";
import {
  usePdfAdapterCurrent,
  usePdfAdapterSelection,
} from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import {
  usePdfAdapterEventBridge,
  type PdfAdapterEventBridge,
} from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfAdapterSelectionHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { TRANSIENT_HIGHLIGHT_CONTENTS } from "@/sections/pdf-viewer/highlights/transient-highlights";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  createSelectionResolutionController,
  type SelectionResolutionBackendPort,
  type SelectionResolutionContext,
  type SelectionResolutionController,
  type SelectionResolutionReport,
  type ViewerSelectionDraft,
} from "./selection-resolution-controller";
import {
  PdfViewerSelectionContext,
  type PdfViewerSelectionContextValue,
} from "./pdf-viewer-selection-context";
import { usePendingSelectionDocumentCleanup } from "./use-pending-selection-document-cleanup";

const FALLBACK_TOAST_DESCRIPTION =
  "Using raw PDF text because OCR or alignment is unavailable.";

const resolveSelection: SelectionResolutionBackendPort = ({
  apiUrl,
  backendDocumentId,
  rawSelection,
  signal,
}) =>
  resolveDocumentSelection(
    apiUrl,
    backendDocumentId,
    { pages: rawSelection.pages, text: rawSelection.text },
    { signal },
  );

function reportSelectionResolution(event: SelectionResolutionReport): void {
  switch (event.type) {
    case "admission-rejected":
      toast.error("Selection was not added", {
        description:
          event.reason === "count-limit"
            ? "You can add at most 32 selections to one message."
            : "Pending selection context can contain at most 50,000 characters. Clear an item and try again.",
      });
      return;
    case "native-clear-failed":
      toast.error("The PDF selection could not be cleared.");
      return;
    case "resolution-limit-fallback":
      toast.error("Resolved selection was too large", {
        description:
          "Using the raw PDF text so the pending context remains within the message limit.",
      });
      return;
    case "annotations-unavailable":
      toast.error("The selection highlight could not be displayed.");
      return;
    case "resolution-failed":
      logApiError(
        `Selection resolution failed for pending entry ${event.entryId}`,
        event.error,
      );
      toast.error("Selection resolution failed", {
        description: FALLBACK_TOAST_DESCRIPTION,
      });
      return;
    case "pending-cleanup-failed":
      logApiError(
        `Failed to retire ${event.entryCount} pending selection entries`,
        event.error,
      );
      return;
    case "owner-cleanup-failed":
      logApiError(
        `Failed to retire pending selection owner ${event.entryId} for document ${event.backendDocumentId}`,
        event.error,
      );
  }
}

export function PdfViewerSelectionControllerRuntime({
  controllerRef,
  registerSelectionEventHandler,
  selectionContext,
  viewerState,
}: {
  controllerRef: React.RefObject<SelectionResolutionController | null>;
  registerSelectionEventHandler: PdfAdapterEventBridge["registerSelectionEventHandler"];
  selectionContext: SelectionResolutionContext;
  viewerState: ViewerState;
}) {
  const handleSelectionEvent = useCallback(
    (
      event: Parameters<
        SelectionResolutionController["handleSelectionEvent"]
      >[0],
    ) => {
      controllerRef.current?.handleSelectionEvent(event);
    },
    [controllerRef],
  );

  useLayoutEffect(() => {
    const controller = createSelectionResolutionController({
      context: selectionContext,
      report: reportSelectionResolution,
      resolveSelection,
    });
    controllerRef.current = controller;
    return () => {
      if (controllerRef.current === controller) {
        controllerRef.current = null;
      }
      controller.dispose();
    };
    // New context values are reconciled below; recreating here would abort
    // otherwise independent in-flight entries on ordinary provider renders.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controllerRef]);

  useLayoutEffect(() => {
    controllerRef.current?.reconcileContext(selectionContext);
  }, [controllerRef, selectionContext]);

  useEffect(() => {
    controllerRef.current?.reconcileOpenDocuments();
  }, [controllerRef, viewerState]);

  usePdfAdapterSelectionHandlerRegistration(
    registerSelectionEventHandler,
    handleSelectionEvent,
  );

  return null;
}

export function PdfViewerSelectionRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const { activeProjectId: projectId, apiUrl } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterCurrent();
  const selectionAdapter = usePdfAdapterSelection();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightController = usePdfViewerHighlightRuntime();
  const controllerRef = useRef<SelectionResolutionController | null>(null);
  const [viewerSelectionDraft, setViewerSelectionDraft] =
    useState<ViewerSelectionDraft | null>(null);
  const {
    completePendingSelectionWithRawFallback,
    pendingSelections,
    removeCapturedPendingSelections,
    reservePendingSelection,
    resolvePendingSelection,
  } = useSelection();

  const selectionContext = useMemo<SelectionResolutionContext>(
    () => ({
      apiUrl,
      projectId,
      clearNativeSelection: selectionAdapter.selectionPort.clearNativeSelection,
      clearTransientHighlightOwner: (viewerDocumentId, ownerKey) =>
        highlightController.clearTransientHighlightOwner(
          { type: "viewer", viewerDocumentId },
          ownerKey,
        ),
      completePendingSelectionWithRawFallback,
      getViewerState: pdfAdapter.getViewerState,
      publishViewerSelectionDraft: setViewerSelectionDraft,
      removeCapturedPendingSelections,
      replaceTransientHighlightOwner: (viewerDocumentId, ownerKey, regions) =>
        highlightController.replaceTransientHighlightOwner(
          viewerDocumentId,
          ownerKey,
          regions,
          { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
        ),
      reservePendingSelection,
      resolvePendingSelection,
      viewerIdentity,
    }),
    [
      apiUrl,
      completePendingSelectionWithRawFallback,
      highlightController,
      pdfAdapter.getViewerState,
      projectId,
      removeCapturedPendingSelections,
      reservePendingSelection,
      resolvePendingSelection,
      selectionAdapter.selectionPort.clearNativeSelection,
      viewerIdentity,
    ],
  );

  const addDraftToContext = useCallback(
    (revision: number) =>
      controllerRef.current?.addDraftToContext(revision) ?? null,
    [],
  );
  const removePendingEntries = useCallback<
    PdfViewerSelectionContextValue["removePendingEntries"]
  >((entries) => controllerRef.current?.removeEntries(entries), []);

  usePendingSelectionDocumentCleanup({
    pendingSelections,
    removePendingEntries,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  const value = useMemo<PdfViewerSelectionContextValue>(
    () => ({
      addDraftToContext,
      removePendingEntries,
      viewerSelectionDraft,
    }),
    [addDraftToContext, removePendingEntries, viewerSelectionDraft],
  );

  return (
    <PdfViewerSelectionContext.Provider value={value}>
      <PdfViewerSelectionControllerRuntime
        controllerRef={controllerRef}
        registerSelectionEventHandler={
          eventBridge.registerSelectionEventHandler
        }
        selectionContext={selectionContext}
        viewerState={documentFacade.viewerState}
      />
      {children}
    </PdfViewerSelectionContext.Provider>
  );
}
