import {
  useCallback,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { PdfAnnotationSubtype } from "@embedpdf/models";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { toast } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import {
  highlightScrollTargetFromRegions,
  regionToHighlightRect,
  unionHighlightRects,
  type DrawableHighlightRegion,
  type HighlightRect,
} from "@/lib/pdf-highlights";
import {
  applyViewerActiveDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  ensureBackendDocumentOpen,
  type BackendDocumentOpenOperation,
  type EnsureBackendDocumentOpenFailureResult,
} from "./backend-document-open";
import type {
  AnnotationCapability,
  DocumentManagerCapability,
} from "./embedpdf-capabilities";
import type {
  ClearDocumentHighlightsTarget,
  ScrollPageTargetOptions,
  ViewerHighlightAnnotationRef,
} from "./types";

interface UseDocumentHighlightActionsOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  openBackendDocument: BackendDocumentOpenOperation;
  projectDocuments: DocumentRead[];
  scrollRef: RefObject<ScrollCapability | null>;
  setDocumentHighlightRefs: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

export function useDocumentHighlightActions({
  annotationRef,
  clearDocumentHighlights,
  docManagerRef,
  openBackendDocument,
  projectDocuments,
  scrollRef,
  setDocumentHighlightRefs,
  setViewerState,
  viewerDocumentsRef,
}: UseDocumentHighlightActionsOptions) {
  const toastBackendOpenFailure = useCallback(
    (failure: EnsureBackendDocumentOpenFailureResult) => {
      switch (failure.reason) {
        case "viewer-unavailable":
          toast.error("PDF viewer is still initializing.");
          return;
        case "open-in-progress":
          toast.warning(failure.message);
          return;
        case "stale-project":
          return;
        case "project-document-missing":
          toast.error("Document is not available in the current project.");
          return;
        case "viewer-document-missing":
          toast.error("Document is not available in the PDF viewer.");
          return;
        case "pdf-fetch-failed":
        case "viewer-open-failed":
          toast.error("Failed to open PDF", {
            description: failure.message,
          });
          return;
      }
    },
    [],
  );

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

      const pageRects = regions.map((region) => ({
        pageIndex: region.page_index,
        rect: regionToHighlightRect(region),
      }));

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

      const openResult = await ensureBackendDocumentOpen({
        backendDocumentId,
        docManager,
        getViewerDocuments: () => viewerDocumentsRef.current,
        openBackendDocument,
        projectDocuments,
      });
      if (!openResult.ok) {
        toastBackendOpenFailure(openResult);
        return;
      }
      if (!docManager) {
        toastBackendOpenFailure({
          ok: false,
          reason: "viewer-unavailable",
          message: "PDF viewer is still initializing.",
        });
        return;
      }
      const { viewerDocumentId } = openResult;
      if (!docManager.isDocumentOpen(viewerDocumentId)) {
        toast.error("Document is not available in the PDF viewer.");
        return;
      }

      docManager.setActiveDocument(viewerDocumentId);
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId,
      });
      setViewerState((current) =>
        applyViewerActiveDocument(current, viewerDocumentId),
      );

      if (!pageRects.length) {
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
      const refs: ViewerHighlightAnnotationRef[] = [];
      const grouped = new Map<number, HighlightRect[]>();
      pageRects.forEach(({ pageIndex, rect }) => {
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
          contents: "Math Reader highlight",
          author: "Math Reader",
          custom: {
            source: "math-reader-highlight",
            transient: true,
          },
        });
        refs.push({ id, pageIndex, rect, segmentRects });
      });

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
      openBackendDocument,
      projectDocuments,
      scrollDocumentToPage,
      setDocumentHighlightRefs,
      setViewerState,
      toastBackendOpenFailure,
      viewerDocumentsRef,
    ],
  );

  return {
    highlightBackendDocumentRegions,
  };
}
