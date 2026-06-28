import { useCallback, useRef, type RefObject } from "react";

import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import {
  viewerDocumentIdsForBackendId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { AnnotationCapability } from "./embedpdf-capabilities";
import {
  buildRestoredTransientHighlight,
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./types";

interface UseTransientHighlightsOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

export function useTransientHighlights({
  annotationRef,
  viewerDocumentsRef,
}: UseTransientHighlightsOptions) {
  const setTransientHighlights = useWorkspaceStateStore(
    (state) => state.setTransientHighlights,
  );
  const clearTransientHighlights = useWorkspaceStateStore(
    (state) => state.clearTransientHighlights,
  );
  const highlightRefs = useRef<Record<string, ViewerHighlightAnnotationRef[]>>(
    {},
  );

  const setDocumentHighlightRefs = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      highlightRefs.current[documentId] = refs;
      setTransientHighlights(documentId, refs);
    },
    [setTransientHighlights],
  );

  const clearDocumentHighlights = useCallback(
    (target: ClearDocumentHighlightsTarget) => {
      const documentIds =
        target.type === "all"
          ? Object.keys(highlightRefs.current)
          : target.type === "viewer"
            ? [target.viewerDocumentId]
            : viewerDocumentIdsForBackendId(
                { documents: viewerDocumentsRef.current },
                target.backendDocumentId,
              );
      const annotation = annotationRef.current;
      if (!annotation) {
        documentIds.forEach((id) => {
          delete highlightRefs.current[id];
          clearTransientHighlights(id);
        });
        return;
      }

      documentIds.forEach((id) => {
        const refs = highlightRefs.current[id] ?? [];
        if (!refs.length) {
          delete highlightRefs.current[id];
          clearTransientHighlights(id);
          return;
        }

        refs.forEach((ref) => {
          const scope = annotation.forDocument(id);
          if (scope.purgeAnnotation) {
            scope.purgeAnnotation(ref.pageIndex, ref.id);
          } else {
            annotation.purgeAnnotation?.(ref.pageIndex, ref.id, id);
          }
        });
        delete highlightRefs.current[id];
        clearTransientHighlights(id);
      });
    },
    [annotationRef, clearTransientHighlights, viewerDocumentsRef],
  );

  const restoreDocumentHighlights = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      const annotation = annotationRef.current;
      if (!annotation || !refs.length) return;
      const scope = annotation.forDocument(documentId);
      const restored: ViewerHighlightAnnotationRef[] = [];

      refs.forEach((ref) => {
        const highlight = buildRestoredTransientHighlight(ref);
        scope.createAnnotation(highlight.pageIndex, highlight.annotation);
        restored.push(highlight.ref);
      });

      highlightRefs.current[documentId] = restored;
      setTransientHighlights(documentId, restored);
    },
    [annotationRef, setTransientHighlights],
  );

  const highlightOpenDocumentRegions = useCallback(
    (documentId: string, regions: DrawableHighlightRegion[]) => {
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: documentId,
      });

      const annotation = annotationRef.current;
      if (!annotation || !regions.length) {
        return;
      }

      const highlights = buildTransientHighlightsFromRegions(regions, {
        contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
      });
      if (!highlights.length) {
        return;
      }

      const scope = annotation.forDocument(documentId);
      const refs: ViewerHighlightAnnotationRef[] = highlights.map(
        ({ pageIndex, annotation, ref }) => {
          scope.createAnnotation(pageIndex, annotation);
          return ref;
        },
      );
      setDocumentHighlightRefs(documentId, refs);
    },
    [annotationRef, clearDocumentHighlights, setDocumentHighlightRefs],
  );

  const clearHighlightState = useCallback(() => {
    highlightRefs.current = {};
    clearTransientHighlights();
  }, [clearTransientHighlights]);

  return {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  };
}
