"use client";

/* eslint-disable react-refresh/only-export-components -- handoff operations share this runtime's state contract. */

import { useAuiState } from "@assistant-ui/react";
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

import { resolveDocumentSelection } from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { useSelection } from "@/providers/selection";
import { MAX_PENDING_SELECTION_COUNT } from "@/providers/selection";
import { useMathReaderChatRuntime } from "@/sections/chat/runtime/chat-runtime-provider";
import type { SubmissionSettlement } from "@/sections/chat/runtime/chat-runtime-coordinator";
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
import { useCommentEditor } from "@/sections/chat/attachments/comment-editor";
import { usePdfCommentActions } from "@/sections/chat/attachments/pdf-attachments";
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
  type ActiveThreadSelectionHandoff,
  type ActiveThreadSelectionHandoffAcknowledgement,
  type PdfViewerSelectionContextValue,
} from "./pdf-viewer-selection-context";
import { usePendingSelectionDocumentCleanup } from "./use-pending-selection-document-cleanup";

const FALLBACK_TOAST_DESCRIPTION =
  "Using raw PDF text because OCR or alignment is unavailable.";

export function acknowledgeActiveThreadSelectionHandoffRegions(
  current: ActiveThreadSelectionHandoff | null,
  revision: number,
  acknowledgements: readonly ActiveThreadSelectionHandoffAcknowledgement[],
): ActiveThreadSelectionHandoff | null {
  if (!current || current.revision !== revision || !acknowledgements.length) {
    return current;
  }
  const acknowledgedByEntry = new Map(
    acknowledgements.map(({ entryId, regions }) => [
      entryId,
      new Set(
        regions.map(
          (region) => `${region.page_index}:${region.bbox_2d.join(":")}`,
        ),
      ),
    ]),
  );
  const entries = current.entries.flatMap((entry) => {
    const acknowledged = acknowledgedByEntry.get(entry.id);
    if (!acknowledged) return [entry];
    const highlightRegions = entry.highlightRegions.filter(
      (region) =>
        !acknowledged.has(`${region.page_index}:${region.bbox_2d.join(":")}`),
    );
    return highlightRegions.length ? [{ ...entry, highlightRegions }] : [];
  });
  return entries.length ? { ...current, entries } : null;
}

export function settleActiveThreadSelectionHandoff(
  current: ActiveThreadSelectionHandoff | null,
  settlement: SubmissionSettlement,
  removePendingEntries: PdfViewerSelectionContextValue["removePendingEntries"],
): ActiveThreadSelectionHandoff | null {
  if (
    !current ||
    current.projectId !== settlement.projectId ||
    current.threadId !== settlement.threadId ||
    current.submissionId !== settlement.submissionId
  ) {
    return current;
  }
  if (settlement.outcome === "admitted") {
    removePendingEntries(current.entries);
    return current;
  }
  return null;
}

export function selectionHandoffMatchesVisibleScope(
  visibleScope: Readonly<{
    localThreadId: string;
    projectId: string;
    threadId: CanonicalThreadId | null;
  }>,
  handoffScope: Readonly<{
    localThreadId: string;
    projectId: string;
    threadId: CanonicalThreadId;
  }>,
): boolean {
  return (
    visibleScope.projectId === handoffScope.projectId &&
    (visibleScope.threadId === null
      ? visibleScope.localThreadId === handoffScope.localThreadId
      : visibleScope.threadId === handoffScope.threadId)
  );
}

export function useActiveThreadSelectionHandoffRuntime(
  removePendingEntries: PdfViewerSelectionContextValue["removePendingEntries"],
): Pick<
  PdfViewerSelectionContextValue,
  | "acknowledgeActiveThreadSelectionHandoff"
  | "activeThreadSelectionHandoff"
  | "handoffPendingEntries"
> {
  const { activeProjectId: projectId, threadId } = useWorkspaceScope();
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const { registerSubmissionSettlementHandler } = useMathReaderChatRuntime();
  const [activeThreadSelectionHandoff, setActiveThreadSelectionHandoff] =
    useState<PdfViewerSelectionContextValue["activeThreadSelectionHandoff"]>(
      null,
    );
  const activeThreadSelectionHandoffRef = useRef(activeThreadSelectionHandoff);
  const activeThreadSelectionHandoffRevisionRef = useRef(0);
  const visibleScopeRef = useRef({
    localThreadId,
    projectId,
    threadId,
  });
  const publishActiveThreadSelectionHandoff = useCallback(
    (next: ActiveThreadSelectionHandoff | null) => {
      activeThreadSelectionHandoffRef.current = next;
      setActiveThreadSelectionHandoff(next);
    },
    [],
  );

  const handoffPendingEntries = useCallback<
    PdfViewerSelectionContextValue["handoffPendingEntries"]
  >(
    (scope, entries) => {
      if (
        !selectionHandoffMatchesVisibleScope(visibleScopeRef.current, scope)
      ) {
        return;
      }
      const capturedEntries = entries
        .slice(0, MAX_PENDING_SELECTION_COUNT)
        .map((entry) => ({
          ...entry,
          highlightRegions: [...entry.highlightRegions],
        }));
      if (!capturedEntries.length) return;
      activeThreadSelectionHandoffRevisionRef.current += 1;
      publishActiveThreadSelectionHandoff({
        ...scope,
        entries: capturedEntries,
        revision: activeThreadSelectionHandoffRevisionRef.current,
      });
    },
    [publishActiveThreadSelectionHandoff],
  );

  const acknowledgeActiveThreadSelectionHandoff = useCallback(
    (
      revision: number,
      acknowledgements: Parameters<
        PdfViewerSelectionContextValue["acknowledgeActiveThreadSelectionHandoff"]
      >[1],
    ) => {
      if (!acknowledgements.length) return;
      publishActiveThreadSelectionHandoff(
        acknowledgeActiveThreadSelectionHandoffRegions(
          activeThreadSelectionHandoffRef.current,
          revision,
          acknowledgements,
        ),
      );
    },
    [publishActiveThreadSelectionHandoff],
  );

  useLayoutEffect(() => {
    const previous = visibleScopeRef.current;
    const current = { localThreadId, projectId, threadId };
    visibleScopeRef.current = current;
    if (
      previous.localThreadId === localThreadId &&
      previous.projectId === projectId &&
      previous.threadId === threadId
    ) {
      return;
    }
    const handoff = activeThreadSelectionHandoffRef.current;
    publishActiveThreadSelectionHandoff(
      handoff && selectionHandoffMatchesVisibleScope(current, handoff)
        ? handoff
        : null,
    );
  }, [localThreadId, projectId, publishActiveThreadSelectionHandoff, threadId]);

  useLayoutEffect(
    () =>
      registerSubmissionSettlementHandler((settlement) => {
        const current = activeThreadSelectionHandoffRef.current;
        const next = settleActiveThreadSelectionHandoff(
          current,
          settlement,
          removePendingEntries,
        );
        if (next === current) return;
        publishActiveThreadSelectionHandoff(next);
      }),
    [
      publishActiveThreadSelectionHandoff,
      registerSubmissionSettlementHandler,
      removePendingEntries,
    ],
  );

  return {
    acknowledgeActiveThreadSelectionHandoff,
    activeThreadSelectionHandoff,
    handoffPendingEntries,
  };
}

const resolveSelection: SelectionResolutionBackendPort = ({
  backendDocumentId,
  rawSelection,
  signal,
  transportApiUrl,
}) =>
  resolveDocumentSelection({
    body: { pages: rawSelection.pages, text: rawSelection.text },
    client: backendClient(transportApiUrl),
    path: { document_id: backendDocumentId },
    signal,
  });

function reportSelectionResolution(event: SelectionResolutionReport): void {
  switch (event.type) {
    case "draft-settled":
    case "attempt-settled":
      return;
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
  const { activeDocumentId, openDocumentIds } = viewerState;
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
  }, [activeDocumentId, controllerRef, openDocumentIds]);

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
  const { clearTransientHighlightOwner, replaceTransientHighlightOwner } =
    highlightController;
  const controllerRef = useRef<SelectionResolutionController | null>(null);
  const removePendingEntries = useCallback<
    PdfViewerSelectionContextValue["removePendingEntries"]
  >((entries) => controllerRef.current?.removeEntries(entries), []);
  const { edit: editComment } = usePdfCommentActions(removePendingEntries);
  const { guardSend } = useCommentEditor();
  const { registerSubmissionSettlementHandler } = useMathReaderChatRuntime();
  const [viewerSelectionDraft, setViewerSelectionDraft] =
    useState<ViewerSelectionDraft | null>(null);
  const {
    acknowledgeActiveThreadSelectionHandoff,
    activeThreadSelectionHandoff,
    handoffPendingEntries,
  } = useActiveThreadSelectionHandoffRuntime(removePendingEntries);
  const {
    completePendingSelectionWithRawFallback,
    pendingSelections,
    removeCapturedPendingSelections,
    reservePendingSelection,
    resolvePendingSelection,
    releasePendingSelections,
    rebindPendingSelectionDocument,
  } = useSelection();

  useEffect(() => {
    const restored = pendingSelections.filter(
      (entry) => entry.needsDocumentRebind,
    );
    for (const entry of restored) {
      const liveId = viewerIdentity.openViewerDocumentIdForBackendId(
        entry.backendDocumentId,
      );
      if (!liveId) continue;
      rebindPendingSelectionDocument(entry.backendDocumentId, liveId);
      replaceTransientHighlightOwner(
        liveId,
        entry.highlightOwner,
        entry.highlightRegions,
        { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
      );
    }
  }, [
    pendingSelections,
    rebindPendingSelectionDocument,
    replaceTransientHighlightOwner,
    viewerIdentity,
    documentFacade.viewerState.openDocumentIds,
  ]);

  useLayoutEffect(
    () =>
      registerSubmissionSettlementHandler((settlement) => {
        if (settlement.projectId !== projectId) return;
        const captured = pendingSelections.filter(
          (entry) => entry.submissionId === settlement.submissionId,
        );
        if (!captured.length) return;
        if (settlement.outcome === "admitted") removePendingEntries(captured);
        else releasePendingSelections(settlement.submissionId);
      }),
    [
      pendingSelections,
      projectId,
      registerSubmissionSettlementHandler,
      releasePendingSelections,
      removePendingEntries,
    ],
  );

  const selectionContext = useMemo<SelectionResolutionContext>(
    () => ({
      projectId,
      clearNativeSelection: selectionAdapter.selectionPort.clearNativeSelection,
      clearTransientHighlightOwner: (viewerDocumentId, ownerKey) =>
        clearTransientHighlightOwner(
          { type: "viewer", viewerDocumentId },
          ownerKey,
        ),
      completePendingSelectionWithRawFallback,
      getViewerState: pdfAdapter.getViewerState,
      publishViewerSelectionDraft: setViewerSelectionDraft,
      removeCapturedPendingSelections,
      replaceTransientHighlightOwner: (viewerDocumentId, ownerKey, regions) =>
        replaceTransientHighlightOwner(viewerDocumentId, ownerKey, regions, {
          contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
        }),
      reservePendingSelection,
      resolvePendingSelection,
      transportApiUrl: apiUrl,
      viewerIdentity,
    }),
    [
      apiUrl,
      clearTransientHighlightOwner,
      completePendingSelectionWithRawFallback,
      pdfAdapter.getViewerState,
      projectId,
      removeCapturedPendingSelections,
      replaceTransientHighlightOwner,
      reservePendingSelection,
      resolvePendingSelection,
      selectionAdapter.selectionPort.clearNativeSelection,
      viewerIdentity,
    ],
  );

  const addDraftToContext = useCallback(
    (revision: number) => {
      if (!guardSend()) return null;
      const result = controllerRef.current?.addDraftToContext(revision) ?? null;
      if (result?.ok) void editComment(result.entry.id, false);
      return result;
    },
    [editComment, guardSend],
  );
  usePendingSelectionDocumentCleanup({
    pendingSelections,
    removePendingEntries,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  const value = useMemo<PdfViewerSelectionContextValue>(
    () => ({
      acknowledgeActiveThreadSelectionHandoff,
      activeThreadSelectionHandoff,
      addDraftToContext,
      openPendingSelectionComment: editComment,
      handoffPendingEntries,
      removePendingEntries,
      viewerSelectionDraft,
    }),
    [
      acknowledgeActiveThreadSelectionHandoff,
      activeThreadSelectionHandoff,
      addDraftToContext,
      editComment,
      handoffPendingEntries,
      removePendingEntries,
      viewerSelectionDraft,
    ],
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
