import { PdfAnnotationSubtype } from "@embedpdf/models";
import { useCallback, useRef, type RefObject } from "react";

import {
  regionToHighlightRect,
  unionHighlightRects,
  type HighlightRect,
  type RegionGeometry,
} from "@/lib/pdf-highlights";
import {
  viewerDocumentIdsForBackendId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { AnnotationCapability } from "./embedpdf-capabilities";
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
    [annotationRef, viewerDocumentsRef],
  );

  const restoreDocumentHighlights = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      const annotation = annotationRef.current;
      if (!annotation || !refs.length) return;
      const scope = annotation.forDocument(documentId);
      const restored: ViewerHighlightAnnotationRef[] = [];

      refs.forEach((ref) => {
        const id = `math-reader-highlight-${crypto.randomUUID()}`;
        scope.createAnnotation(ref.pageIndex, {
          id,
          type: PdfAnnotationSubtype.HIGHLIGHT,
          pageIndex: ref.pageIndex,
          rect: ref.rect,
          segmentRects: ref.segmentRects,
          opacity: 0.32,
          strokeColor: "#f59e0b",
          contents: "Math Reader highlight",
          author: "Math Reader",
          custom: {
            source: "math-reader-highlight",
            transient: true,
          },
        });
        restored.push({ ...ref, id });
      });

      highlightRefs.current[documentId] = restored;
    },
    [annotationRef],
  );

  const highlightOpenDocumentRegions = useCallback(
    (documentId: string, regions: RegionGeometry[]) => {
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: documentId,
      });

      const annotation = annotationRef.current;
      if (!annotation || !regions.length) {
        return;
      }

      const normalized = regions
        .map((region) => ({
          pageIndex: region.page_index,
          rect: regionToHighlightRect(region),
        }))
        .filter(
          (
            item,
          ): item is {
            pageIndex: number;
            rect: HighlightRect;
          } =>
            item.rect !== null &&
            Number.isInteger(item.pageIndex) &&
            item.pageIndex >= 0,
        );
      if (!normalized.length) {
        return;
      }

      const scope = annotation.forDocument(documentId);
      const refs: ViewerHighlightAnnotationRef[] = [];
      const grouped = new Map<number, HighlightRect[]>();
      normalized.forEach(({ pageIndex, rect }) => {
        const existing = grouped.get(pageIndex) ?? [];
        existing.push(rect);
        grouped.set(pageIndex, existing);
      });

      grouped.forEach((segmentRects, pageIndex) => {
        const rect = unionHighlightRects(segmentRects);
        if (!rect) {
          return;
        }

        const id = `math-reader-highlight-${crypto.randomUUID()}`;
        scope.createAnnotation(pageIndex, {
          id,
          type: PdfAnnotationSubtype.HIGHLIGHT,
          pageIndex,
          rect,
          segmentRects,
          opacity: 0.32,
          strokeColor: "#f59e0b",
          contents: "Math Reader expanded selection",
          author: "Math Reader",
          custom: {
            source: "math-reader-highlight",
            transient: true,
          },
        });
        refs.push({ id, pageIndex, rect, segmentRects });
      });
      setDocumentHighlightRefs(documentId, refs);
    },
    [annotationRef, clearDocumentHighlights, setDocumentHighlightRefs],
  );

  const clearHighlightState = useCallback(() => {
    highlightRefs.current = {};
  }, []);

  return {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  };
}
