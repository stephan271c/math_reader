"use client";

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { useThreadSelectionHighlights } from "@/hooks/use-server-state";
import { logApiError } from "@/lib/frontend-logger";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import { chatAnchorActivePageRange } from "@/sections/pdf-viewer/chat-anchor-active-page-range";
import { usePdfAdapterHighlight } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerSelection } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfViewerHighlightRuntime } from "./pdf-viewer-highlight-runtime";
import {
  ActiveThreadSelectionHighlightController,
  mergeActiveThreadHighlightRegions,
  type ActiveThreadHighlightReservation,
  type ActiveThreadHighlightScope,
} from "./active-thread-selection-highlight-controller";

/** Owns transient geometry for exactly the selected thread and active reader range. */
export function ActiveThreadSelectionHighlightRuntime() {
  const { activeProjectId: projectId, apiUrl, threadId } = useWorkspaceScope();
  const documentFacade = usePdfViewerDocument();
  const { transientAnnotationPort } = usePdfAdapterHighlight();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const highlightRuntime = usePdfViewerHighlightRuntime();
  const {
    acknowledgeActiveThreadSelectionHandoff,
    activeThreadSelectionHandoff,
  } = usePdfViewerSelection();
  const [controller] = useState(
    () => new ActiveThreadSelectionHighlightController(),
  );
  const [annotationRetryRevision, setAnnotationRetryRevision] = useState(0);
  const annotationRetryCountRef = useRef(0);
  const annotationStabilizationPassRef = useRef(0);
  const viewerDocumentId = documentFacade.viewerState.activeDocumentId;
  const backendDocumentId = viewerDocumentId
    ? viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId)
    : null;
  const currentPageNumber = viewerDocumentId
    ? (documentFacade.currentPageByDocument[viewerDocumentId] ?? 1)
    : 1;
  const { pageEnd, pageStart } = chatAnchorActivePageRange(currentPageNumber);
  const scope = useMemo<ActiveThreadHighlightScope | null>(
    () =>
      threadId && viewerDocumentId && backendDocumentId && projectId
        ? {
            apiUrl,
            backendDocumentId,
            pageEnd,
            pageStart,
            projectId,
            threadId,
            viewerDocumentId,
          }
        : null,
    [
      apiUrl,
      backendDocumentId,
      pageEnd,
      pageStart,
      projectId,
      threadId,
      viewerDocumentId,
    ],
  );
  const reservationRef = useRef<ActiveThreadHighlightReservation | null>(null);
  const highlightsQuery = useThreadSelectionHighlights(
    apiUrl,
    projectId,
    threadId,
    backendDocumentId ?? "",
    pageStart,
    pageEnd,
    scope !== null,
  );
  const durableRegions = useMemo<DrawableHighlightRegion[]>(
    () =>
      highlightsQuery.data.map(({ page_index: pageIndex, rect }) => ({
        page_index: pageIndex,
        bbox_2d: [rect.x0, rect.y0, rect.x1, rect.y1],
      })),
    [highlightsQuery.data],
  );
  const optimisticHandoff = useMemo(() => {
    if (
      !scope ||
      !activeThreadSelectionHandoff ||
      activeThreadSelectionHandoff.apiUrl !== scope.apiUrl ||
      activeThreadSelectionHandoff.projectId !== scope.projectId ||
      activeThreadSelectionHandoff.threadId !== scope.threadId
    ) {
      return null;
    }
    return {
      regions: activeThreadSelectionHandoff.entries
        .filter(
          (entry) =>
            entry.backendDocumentId === scope.backendDocumentId &&
            entry.viewerDocumentId === scope.viewerDocumentId,
        )
        .flatMap((entry) => entry.highlightRegions)
        .filter(
          (region) =>
            scope.pageStart <= region.page_index &&
            region.page_index <= scope.pageEnd,
        ),
      revision: activeThreadSelectionHandoff.revision,
    };
  }, [activeThreadSelectionHandoff, scope]);
  const regions = useMemo(() => {
    return mergeActiveThreadHighlightRegions(
      durableRegions,
      optimisticHandoff?.regions ?? [],
    );
  }, [durableRegions, optimisticHandoff]);

  useEffect(() => {
    if (!highlightsQuery.isSuccess || !optimisticHandoff) return;
    const durableKeys = new Set(
      durableRegions.map(
        (region) => `${region.page_index}:${region.bbox_2d.join(":")}`,
      ),
    );
    if (
      optimisticHandoff.regions.every((region) =>
        durableKeys.has(`${region.page_index}:${region.bbox_2d.join(":")}`),
      )
    ) {
      acknowledgeActiveThreadSelectionHandoff(optimisticHandoff.revision);
    }
  }, [
    acknowledgeActiveThreadSelectionHandoff,
    durableRegions,
    highlightsQuery.isSuccess,
    optimisticHandoff,
  ]);

  useLayoutEffect(() => {
    annotationRetryCountRef.current = 0;
    annotationStabilizationPassRef.current = 0;
    reservationRef.current = controller.reconcileScope(
      scope,
      highlightRuntime.clearTransientHighlightOwner,
    );
  }, [controller, highlightRuntime.clearTransientHighlightOwner, scope]);
  useLayoutEffect(
    () => () =>
      controller.dispose(highlightRuntime.clearTransientHighlightOwner),
    [controller, highlightRuntime.clearTransientHighlightOwner],
  );

  useEffect(() => {
    if (!scope || !highlightsQuery.isSuccess) return;
    let reservation = reservationRef.current;
    if (!reservation || reservation.scope !== scope) {
      reservation = controller.reconcileScope(
        scope,
        highlightRuntime.clearTransientHighlightOwner,
      );
      reservationRef.current = reservation;
    }
    if (!reservation) return;
    let applyFailure: unknown;
    const applied = controller.apply(reservation, regions, {
      clear: highlightRuntime.clearTransientHighlightOwner,
      replace: highlightRuntime.replaceTransientHighlightOwner,
      reportFailure: (error) => {
        applyFailure = error;
      },
    });
    if (applied) {
      annotationRetryCountRef.current = 0;
      annotationStabilizationPassRef.current += 1;
      if (annotationStabilizationPassRef.current >= 12) return;
      const stabilizationRetry = globalThis.setTimeout(
        () => setAnnotationRetryRevision((revision) => revision + 1),
        250,
      );
      return () => globalThis.clearTimeout(stabilizationRetry);
    }
    if (applyFailure === undefined) {
      reservationRef.current = controller.reconcileScope(
        scope,
        highlightRuntime.clearTransientHighlightOwner,
      );
    }
    annotationRetryCountRef.current += 1;
    if (annotationRetryCountRef.current >= 200) {
      logApiError(
        "Failed to display active-thread selection highlights",
        applyFailure ?? new Error("PDF annotations are unavailable."),
      );
      return;
    }
    const retry = globalThis.setTimeout(
      () => setAnnotationRetryRevision((revision) => revision + 1),
      50,
    );
    return () => globalThis.clearTimeout(retry);
  }, [
    annotationRetryRevision,
    documentFacade.viewerState,
    controller,
    highlightRuntime,
    highlightsQuery.data,
    highlightsQuery.isSuccess,
    scope,
    regions,
    transientAnnotationPort,
    viewerIdentity,
  ]);

  useEffect(() => {
    if (!scope || !highlightsQuery.isError) return;
    const reservation = reservationRef.current;
    if (!reservation || reservation.scope !== scope) return;
    controller.fail(reservation, highlightsQuery.error, {
      clear: highlightRuntime.clearTransientHighlightOwner,
      reportFailure: (error) =>
        logApiError("Failed to load active-thread selection highlights", error),
    });
  }, [
    controller,
    highlightRuntime.clearTransientHighlightOwner,
    highlightsQuery.error,
    highlightsQuery.isError,
    scope,
  ]);

  return null;
}
