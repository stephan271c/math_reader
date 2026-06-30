import { useCallback, useEffect, useRef, type RefObject } from "react";

import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import {
  viewerDocumentIdsForBackendId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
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

const EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF = {
  current: {},
} satisfies RefObject<Record<string, string>>;

interface UseTransientHighlightsOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  localUploadBackendDocumentIdsRef?: RefObject<Record<string, string>>;
  viewerState: ViewerState;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

export function useTransientHighlights({
  annotationRef,
  localUploadBackendDocumentIdsRef = EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF,
  viewerState,
  viewerDocumentsRef,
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
                { documents: viewerDocumentsRef.current },
                target.backendDocumentId,
                {
                  localUploadBackendDocumentIds:
                    localUploadBackendDocumentIdsRef.current,
                },
              );
      const annotation = annotationRef.current;
      if (!annotation) {
        documentIds.forEach((id) => {
          delete highlightRefs.current[id];
        });
        return;
      }

      documentIds.forEach((id) => {
        const refs = highlightRefs.current[id] ?? [];
        if (!refs.length) {
          delete highlightRefs.current[id];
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
      });
    },
    [annotationRef, localUploadBackendDocumentIdsRef, viewerDocumentsRef],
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
    },
    [annotationRef],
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
