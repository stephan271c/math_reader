import { useEffect, useMemo } from "react";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useSelection } from "@/providers/selection";
import { usePdfAdapterHighlight } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-context";
import { usePdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { TRANSIENT_HIGHLIGHT_CONTENTS } from "@/sections/pdf-viewer/highlights/transient-highlights";

export function usePendingSelectionHighlights() {
  const { pendingSelections, rebindPendingSelectionDocument } = useSelection();
  const { viewerState } = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const { replaceTransientHighlightOwner } = usePdfViewerHighlightRuntime();
  const { annotationCapabilityRevision, transientAnnotationPort } =
    usePdfAdapterHighlight();
  const pendingSelectionsRef = useLatestRef(pendingSelections);
  // Comment buffers and submission reservations do not change PDF geometry.
  const geometryKey = useMemo(
    () =>
      JSON.stringify(
        pendingSelections.map((entry) => [
          entry.id,
          entry.backendDocumentId,
          entry.viewerDocumentId,
          entry.highlightRegions,
        ]),
      ),
    [pendingSelections],
  );

  useEffect(() => {
    // Document binding and annotation readiness have separate lifetimes.
    // Reapply every pending owner when the viewer becomes ready or is replaced,
    // including entries already bound before its annotation layer was cleared.
    for (const entry of pendingSelectionsRef.current) {
      const liveId = viewerIdentity.openViewerDocumentIdForBackendId(
        entry.backendDocumentId,
      );
      if (!liveId) continue;
      // Record the live document even if drawing must wait for readiness,
      // so closing that document can still retire its pending entries.
      rebindPendingSelectionDocument(entry.backendDocumentId, liveId);
      replaceTransientHighlightOwner(
        liveId,
        entry.highlightOwner,
        entry.highlightRegions,
        { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
      );
    }
  }, [
    annotationCapabilityRevision,
    geometryKey,
    pendingSelectionsRef,
    rebindPendingSelectionDocument,
    replaceTransientHighlightOwner,
    transientAnnotationPort,
    viewerIdentity,
    viewerState,
  ]);
}
