"use client";

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { useThreadSelectionHighlights } from "@/hooks/use-server-state";
import { useLatestRef } from "@/hooks/use-latest-ref";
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
  ActiveThreadApplyFailureReporter,
  ActiveThreadSelectionHighlightController,
  durableHandoffAcknowledgements,
  mergeActiveThreadHighlightRegions,
  projectActiveThreadSelectionHandoff,
  type ActiveThreadHighlightReservation,
  type ActiveThreadHighlightScope,
} from "./active-thread-selection-highlight-controller";
import type {
  ClearTransientHighlightOwner,
  ReplaceTransientHighlightOwner,
} from "./transient-highlight-controller";

const reportHighlightApplyFailure = (error: unknown) =>
  logApiError("Failed to display active-thread selection highlights", error);
const reportHighlightLoadFailure = (error: unknown) =>
  logApiError("Failed to load active-thread selection highlights", error);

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
    return projectActiveThreadSelectionHandoff(
      scope,
      activeThreadSelectionHandoff,
    );
  }, [activeThreadSelectionHandoff, scope]);
  const regions = useMemo(() => {
    return mergeActiveThreadHighlightRegions(
      durableRegions,
      optimisticHandoff?.regions ?? [],
    );
  }, [durableRegions, optimisticHandoff]);
  const canApplyRegions =
    highlightsQuery.isSuccess || Boolean(optimisticHandoff?.regions.length);
  const annotationReadiness = useMemo(
    () => ({
      transientAnnotationPort,
      viewerState: documentFacade.viewerState,
    }),
    [documentFacade.viewerState, transientAnnotationPort],
  );
  const queryFailure = useMemo(
    () => (highlightsQuery.isError ? { error: highlightsQuery.error } : null),
    [highlightsQuery.error, highlightsQuery.isError],
  );

  useEffect(() => {
    if (!highlightsQuery.isSuccess || !optimisticHandoff) return;
    const acknowledgements = durableHandoffAcknowledgements(
      optimisticHandoff,
      durableRegions,
    );
    if (acknowledgements.length) {
      acknowledgeActiveThreadSelectionHandoff(
        optimisticHandoff.revision,
        acknowledgements,
      );
    }
  }, [
    acknowledgeActiveThreadSelectionHandoff,
    durableRegions,
    highlightsQuery.isSuccess,
    optimisticHandoff,
  ]);

  return (
    <ActiveThreadHighlightApplicationRuntime
      canApplyRegions={canApplyRegions}
      clear={highlightRuntime.clearTransientHighlightOwner}
      optimisticRegionsAvailable={Boolean(optimisticHandoff?.regions.length)}
      queryFailure={queryFailure}
      readiness={annotationReadiness}
      regions={regions}
      replace={highlightRuntime.replaceTransientHighlightOwner}
      reportApplyFailure={reportHighlightApplyFailure}
      reportLoadFailure={reportHighlightLoadFailure}
      scope={scope}
    />
  );
}

/** Applies one selected-scope owner from event-driven query/viewer readiness. */
export function ActiveThreadHighlightApplicationRuntime({
  canApplyRegions,
  clear,
  optimisticRegionsAvailable,
  queryFailure,
  readiness,
  regions,
  replace,
  reportApplyFailure,
  reportLoadFailure,
  scope,
}: {
  canApplyRegions: boolean;
  clear: ClearTransientHighlightOwner;
  optimisticRegionsAvailable: boolean;
  queryFailure: Readonly<{ error: unknown }> | null;
  readiness: object;
  regions: DrawableHighlightRegion[];
  replace: ReplaceTransientHighlightOwner;
  reportApplyFailure: (error: unknown) => void;
  reportLoadFailure: (error: unknown) => void;
  scope: ActiveThreadHighlightScope | null;
}) {
  const [controller] = useState(
    () => new ActiveThreadSelectionHighlightController(),
  );
  const [applyFailureReporter] = useState(
    () => new ActiveThreadApplyFailureReporter(),
  );
  const reservationRef = useRef<ActiveThreadHighlightReservation | null>(null);

  useLayoutEffect(() => {
    reservationRef.current = controller.reconcileScope(scope, clear);
  }, [clear, controller, scope]);
  useLayoutEffect(() => {
    if (!scope || canApplyRegions) return;
    const reservation = reservationRef.current;
    if (!reservation || reservation.scope !== scope) return;
    controller.clearIfCurrent(reservation, clear);
  }, [canApplyRegions, clear, controller, scope]);
  useLayoutEffect(() => () => controller.dispose(clear), [clear, controller]);

  const regionsRef = useLatestRef(regions);
  const regionsKey = useMemo(
    () =>
      regions
        .map((region) => `${region.page_index}:${region.bbox_2d.join(":")}`)
        .join("|"),
    [regions],
  );
  const applyEpisode = useMemo(
    () => ({
      readiness,
      replace,
      regionsKey,
      scope,
    }),
    [readiness, regionsKey, replace, scope],
  );

  useEffect(() => {
    if (!scope || !canApplyRegions) return;
    let reservation = reservationRef.current;
    if (!reservation || reservation.scope !== scope) {
      reservation = controller.reconcileScope(scope, clear);
      reservationRef.current = reservation;
    }
    if (!reservation) return;
    const applied = controller.apply(reservation, regionsRef.current, {
      clear,
      replace,
      reportFailure: (error) => {
        applyFailureReporter.report(applyEpisode, error, reportApplyFailure);
      },
    });
    if (applied) applyFailureReporter.acceptSuccess();
  }, [
    applyFailureReporter,
    applyEpisode,
    canApplyRegions,
    clear,
    controller,
    regionsRef,
    replace,
    reportApplyFailure,
    scope,
  ]);

  useEffect(() => {
    if (!scope || !queryFailure) return;
    if (optimisticRegionsAvailable) {
      reportLoadFailure(queryFailure.error);
      return;
    }
    const reservation = reservationRef.current;
    if (!reservation || reservation.scope !== scope) return;
    controller.fail(reservation, queryFailure.error, {
      clear,
      reportFailure: reportLoadFailure,
    });
  }, [
    clear,
    controller,
    optimisticRegionsAvailable,
    queryFailure,
    reportLoadFailure,
    scope,
  ]);

  return null;
}
