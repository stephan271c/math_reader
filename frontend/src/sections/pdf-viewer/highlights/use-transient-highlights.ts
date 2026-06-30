import { useCallback, useEffect, useRef, type RefObject } from "react";

import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import {
  viewerDocumentIdsForBackendId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import {
  buildRestoredTransientHighlight,
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";

const EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF = {
  current: {},
} satisfies RefObject<Record<string, string>>;

interface UseTransientHighlightsOptions {
  annotationPort: TransientAnnotationAdapterPort;
  localUploadBackendDocumentIdsRef?: RefObject<Record<string, string>>;
  viewerState: ViewerState;
  getViewerDocuments: () => ViewerState["documents"];
}

export function useTransientHighlights({
  annotationPort,
  localUploadBackendDocumentIdsRef = EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF,
  getViewerDocuments,
  viewerState,
}: UseTransientHighlightsOptions) {
  const highlightRefs = useRef<Record<string, ViewerHighlightAnnotationRef[]>>(
    {},
  );

  const setDocumentHighlightRefs = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      highlightRefs.current[documentId] = refs;
    },
    [],
  );

  const clearDocumentHighlights = useCallback(
    (target: ClearDocumentHighlightsTarget) => {
      const documentIds =
        target.type === "all"
          ? Object.keys(highlightRefs.current)
          : target.type === "viewer"
            ? [target.viewerDocumentId]
            : viewerDocumentIdsForBackendId(
                { documents: getViewerDocuments() },
                target.backendDocumentId,
                {
                  localUploadBackendDocumentIds:
                    localUploadBackendDocumentIdsRef.current,
                },
              );
      documentIds.forEach((id) => {
        const refs = highlightRefs.current[id] ?? [];
        if (!refs.length) {
          delete highlightRefs.current[id];
          return;
        }

        refs.forEach((ref) => {
          annotationPort.purgeAnnotation(id, ref.pageIndex, ref.id);
        });
        delete highlightRefs.current[id];
      });
    },
    [annotationPort, localUploadBackendDocumentIdsRef, getViewerDocuments],
  );

  const restoreDocumentHighlights = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      if (!refs.length) return;
      const restored: ViewerHighlightAnnotationRef[] = [];

      refs.forEach((ref) => {
        const highlight = buildRestoredTransientHighlight(ref);
        annotationPort.createAnnotation(
          documentId,
          highlight.pageIndex,
          highlight.annotation,
        );
        restored.push(highlight.ref);
      });

      highlightRefs.current[documentId] = restored;
    },
    [annotationPort],
  );

  const highlightOpenDocumentRegions = useCallback(
    (documentId: string, regions: DrawableHighlightRegion[]) => {
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: documentId,
      });

      if (!regions.length) {
        return;
      }

      const highlights = buildTransientHighlightsFromRegions(regions, {
        contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
      });
      if (!highlights.length) {
        return;
      }

      const refs: ViewerHighlightAnnotationRef[] = highlights.map(
        ({ pageIndex, annotation, ref }) => {
          annotationPort.createAnnotation(documentId, pageIndex, annotation);
          return ref;
        },
      );
      setDocumentHighlightRefs(documentId, refs);
    },
    [annotationPort, clearDocumentHighlights, setDocumentHighlightRefs],
  );

  const clearHighlightState = useCallback(() => {
    highlightRefs.current = {};
  }, []);

  useEffect(() => {
    const openDocumentIds = new Set(viewerState.openDocumentIds);
    for (const viewerDocumentId of Object.keys(highlightRefs.current)) {
      if (!openDocumentIds.has(viewerDocumentId)) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId,
        });
      }
    }
  }, [clearDocumentHighlights, viewerState.openDocumentIds]);

  useEffect(() => () => clearHighlightState(), [clearHighlightState]);

  return {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  };
}
