import { useCallback, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { toast } from "sonner";

import {
  highlightScrollTargetFromRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf-highlights";
import { toastablePdfAdapterError } from "./backend-document-open";
import type {
  AnnotationCapability,
  DocumentManagerCapability,
} from "./embedpdf-capabilities";
import {
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";
import type {
  ClearDocumentHighlightsTarget,
  ScrollPageTargetOptions,
  ViewerHighlightAnnotationRef,
} from "./types";

interface UseDocumentHighlightActionsOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  ensureBackendDocumentOpen: (
    backendDocumentId: string,
  ) => Promise<string | null>;
  scrollRef: RefObject<ScrollCapability | null>;
  setAdapterActiveDocument: (documentId: string | null) => void;
  setDocumentHighlightRefs: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
}

export function useDocumentHighlightActions({
  annotationRef,
  clearDocumentHighlights,
  docManagerRef,
  ensureBackendDocumentOpen,
  scrollRef,
  setAdapterActiveDocument,
  setDocumentHighlightRefs,
}: UseDocumentHighlightActionsOptions) {
  const scrollDocumentToPage = useCallback(
    (
      documentId: string,
      pageIndex: number,
      options?: ScrollPageTargetOptions,
    ) => {
      if (!Number.isInteger(pageIndex) || pageIndex < 0) {
        return;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return;
      }
      const scope = scroll.forDocument?.(documentId) ?? scroll;
      scope.scrollToPage({
        pageNumber: pageIndex + 1,
        pageCoordinates: options?.pageCoordinates,
        behavior: "smooth",
        alignX: options?.alignX ?? 50,
        alignY: options?.alignY ?? 50,
      });
    },
    [scrollRef],
  );

  const highlightBackendDocumentRegions = useCallback(
    async (
      backendDocumentId: string,
      regions: DrawableHighlightRegion[],
      options?: { pageIndices?: number[] },
    ) => {
      const docManager = docManagerRef.current;
      const annotation = annotationRef.current;

      const scrollTarget = highlightScrollTargetFromRegions(regions);
      const firstPageIndex =
        scrollTarget?.pageIndex ??
        options?.pageIndices?.find((pageIndex) => Number.isInteger(pageIndex));
      const scrollTargetOptions = scrollTarget
        ? {
            pageCoordinates: scrollTarget.pageCoordinates,
            alignX: 50,
            alignY: 20,
          }
        : undefined;

      let viewerDocumentId: string | null;
      try {
        viewerDocumentId = await ensureBackendDocumentOpen(backendDocumentId);
      } catch (error) {
        const toastError = toastablePdfAdapterError(error);
        toast.error(toastError.title, {
          description: toastError.description,
        });
        return;
      }
      if (viewerDocumentId === null) {
        return;
      }
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }
      if (!docManager.isDocumentOpen(viewerDocumentId)) {
        toast.error("Document is not available in the PDF viewer.");
        return;
      }

      docManager.setActiveDocument(viewerDocumentId);
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId,
      });
      setAdapterActiveDocument(viewerDocumentId);

      const highlights = buildTransientHighlightsFromRegions(regions, {
        contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      });

      if (!highlights.length) {
        if (firstPageIndex !== undefined) {
          scrollDocumentToPage(
            viewerDocumentId,
            firstPageIndex,
            scrollTargetOptions,
          );
          toast.warning("No usable highlight geometry was available.");
          return;
        }
        toast.error("No usable highlight geometry was available.");
        return;
      }

      if (!annotation) {
        if (firstPageIndex !== undefined) {
          scrollDocumentToPage(
            viewerDocumentId,
            firstPageIndex,
            scrollTargetOptions,
          );
        }
        toast.error("PDF annotations are still initializing.");
        return;
      }

      const scope = annotation.forDocument(viewerDocumentId);
      const refs: ViewerHighlightAnnotationRef[] = highlights.map(
        ({ pageIndex, annotation, ref }) => {
          scope.createAnnotation(pageIndex, annotation);
          return ref;
        },
      );

      setDocumentHighlightRefs(viewerDocumentId, refs);
      if (process.env.NODE_ENV !== "production") {
        (
          window as typeof window & {
            __mathReaderLastHighlight?: {
              documentId: string;
              refCount: number;
            };
          }
        ).__mathReaderLastHighlight = {
          documentId: viewerDocumentId,
          refCount: refs.length,
        };
      }
      if (firstPageIndex !== undefined) {
        scrollDocumentToPage(
          viewerDocumentId,
          firstPageIndex,
          scrollTargetOptions,
        );
      }
    },
    [
      annotationRef,
      clearDocumentHighlights,
      docManagerRef,
      ensureBackendDocumentOpen,
      scrollDocumentToPage,
      setAdapterActiveDocument,
      setDocumentHighlightRefs,
    ],
  );

  return {
    highlightBackendDocumentRegions,
  };
}
