import { useCallback } from "react";
import { toast } from "sonner";

import {
  highlightScrollTargetFromRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf-highlights";
import {
  openViewerDocumentIdForBackendId,
  type ViewerDocumentBackendLookup,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type {
  CitationHighlightAdapterPort,
} from "@/sections/pdf-viewer/adapter/types";
import { toastablePdfAdapterError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import {
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";

interface UseDocumentHighlightActionsOptions {
  adapter: CitationHighlightAdapterPort;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  ensureBackendDocumentOpen: (backendDocumentId: string) => Promise<void>;
  getViewerBackendLookup?: () => ViewerDocumentBackendLookup;
  getViewerState: () => ViewerState;
  setDocumentHighlightRefs: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
}

export function useDocumentHighlightActions({
  adapter,
  clearDocumentHighlights,
  ensureBackendDocumentOpen,
  getViewerBackendLookup = () => ({}),
  getViewerState,
  setDocumentHighlightRefs,
}: UseDocumentHighlightActionsOptions) {
  const highlightBackendDocumentRegions = useCallback(
    async (
      backendDocumentId: string,
      regions: DrawableHighlightRegion[],
      options?: { pageIndices?: number[] },
    ) => {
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

      try {
        await ensureBackendDocumentOpen(backendDocumentId);
      } catch (error) {
        const toastError = toastablePdfAdapterError(error);
        toast.error(toastError.title, {
          description: toastError.description,
        });
        return;
      }
      const viewerDocumentId = openViewerDocumentIdForBackendId(
        getViewerState(),
        backendDocumentId,
        getViewerBackendLookup(),
      );
      if (!viewerDocumentId) {
        return;
      }

      if (!adapter.isViewerDocumentAvailable(viewerDocumentId)) {
        toast.error("Document is not available in the PDF viewer.");
        return;
      }

      adapter.activateViewerDocument(viewerDocumentId);
      clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId,
      });

      const highlights = buildTransientHighlightsFromRegions(regions, {
        contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      });

      if (!highlights.length) {
        if (firstPageIndex !== undefined) {
          adapter.scrollToPage(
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

      const refs: ViewerHighlightAnnotationRef[] = [];
      for (const { pageIndex, annotation, ref } of highlights) {
        const created = adapter.createAnnotation(
          viewerDocumentId,
          pageIndex,
          annotation,
        );
        if (!created) {
          if (firstPageIndex !== undefined) {
            adapter.scrollToPage(
              viewerDocumentId,
              firstPageIndex,
              scrollTargetOptions,
            );
          }
          toast.error("PDF annotations are still initializing.");
          return;
        }
        refs.push(ref);
      }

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
        adapter.scrollToPage(
          viewerDocumentId,
          firstPageIndex,
          scrollTargetOptions,
        );
      }
    },
    [
      adapter,
      clearDocumentHighlights,
      ensureBackendDocumentOpen,
      getViewerBackendLookup,
      getViewerState,
      setDocumentHighlightRefs,
    ],
  );

  return {
    highlightBackendDocumentRegions,
  };
}
