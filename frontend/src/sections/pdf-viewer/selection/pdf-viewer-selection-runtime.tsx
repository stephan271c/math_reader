"use client";

import {
  useCallback,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
} from "react";
import { toast } from "sonner";

import { resolveDocumentSelection } from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { useSelection } from "@/providers/selection";
import { usePdfAdapterCurrent } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import {
  usePdfAdapterEventBridge,
  type PdfAdapterEventBridge,
} from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfAdapterSelectionHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import {
  SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "@/sections/pdf-viewer/highlights/transient-highlights";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  createSelectionResolutionController,
  type SelectionResolutionBackendPort,
  type SelectionResolutionContext,
  type SelectionResolutionController,
  type SelectionResolutionReport,
} from "./selection-resolution-controller";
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
  if (event.type === "annotations-unavailable") {
    toast.error("PDF annotations are still initializing.");
    return;
  }

  logApiError("Selection resolution failed", event.error);
  toast.error("Selection resolution failed", {
    description: FALLBACK_TOAST_DESCRIPTION,
  });
}

export function PdfViewerSelectionControllerRuntime({
  registerSelectionHandler,
  selectionContext,
  viewerState,
}: {
  registerSelectionHandler: PdfAdapterEventBridge["registerSelectionHandler"];
  selectionContext: SelectionResolutionContext;
  viewerState: ViewerState;
}) {
  const selectionControllerRef = useRef<SelectionResolutionController | null>(
    null,
  );
  const createController = useEffectEvent(() =>
    createSelectionResolutionController({
      context: selectionContext,
      report: reportSelectionResolution,
      resolveSelection,
    }),
  );
  const handleSelectionChange = useCallback(
    async (
      change: Parameters<
        SelectionResolutionController["handleSelectionChange"]
      >[0],
    ) => {
      await selectionControllerRef.current?.handleSelectionChange(change);
    },
    [],
  );

  useLayoutEffect(() => {
    const selectionController = createController();
    selectionControllerRef.current = selectionController;

    return () => {
      if (selectionControllerRef.current === selectionController) {
        selectionControllerRef.current = null;
      }
      selectionController.dispose();
    };
  }, []);

  useLayoutEffect(() => {
    selectionControllerRef.current?.reconcileContext(selectionContext);
  }, [selectionContext]);

  useEffect(() => {
    selectionControllerRef.current?.reconcileOpenDocuments();
  }, [viewerState]);

  usePdfAdapterSelectionHandlerRegistration(
    registerSelectionHandler,
    handleSelectionChange,
  );

  return null;
}

export function PdfViewerSelectionRuntime() {
  const { apiUrl } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterCurrent();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightController = usePdfViewerHighlightRuntime();
  const { clearTransientHighlightOwner, replaceTransientHighlightOwner } =
    highlightController;

  const {
    clearPendingSelection,
    clearPendingSelectionForDocument,
    pendingSelection,
    setPendingSelection,
  } = useSelection();

  usePendingSelectionDocumentCleanup({
    clearPendingSelection,
    pendingSelection,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  const selectionContext = useMemo(
    () => ({
      apiUrl,
      clearTransientHighlightOwner: (
        viewerDocumentId: string,
        ownerKey: Parameters<typeof clearTransientHighlightOwner>[1],
      ) =>
        clearTransientHighlightOwner(
          { type: "viewer", viewerDocumentId },
          ownerKey,
        ),
      clearPendingSelectionForDocument,
      getViewerState: pdfAdapter.getViewerState,
      replaceTransientHighlightOwner: (
        viewerDocumentId: string,
        ownerKey: Parameters<typeof replaceTransientHighlightOwner>[1],
        regions: Parameters<typeof replaceTransientHighlightOwner>[2],
      ) =>
        replaceTransientHighlightOwner(viewerDocumentId, ownerKey, regions, {
          contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
        }),
      publishPendingSelection: setPendingSelection,
      selectionHighlightOwnerKey: SELECTION_PREVIEW_HIGHLIGHT_OWNER,
      viewerIdentity,
    }),
    [
      apiUrl,
      clearTransientHighlightOwner,
      clearPendingSelectionForDocument,
      pdfAdapter.getViewerState,
      replaceTransientHighlightOwner,
      setPendingSelection,
      viewerIdentity,
    ],
  );
  return (
    <PdfViewerSelectionControllerRuntime
      registerSelectionHandler={eventBridge.registerSelectionHandler}
      selectionContext={selectionContext}
      viewerState={documentFacade.viewerState}
    />
  );
}
