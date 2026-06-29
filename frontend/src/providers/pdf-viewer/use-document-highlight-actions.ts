import { useCallback, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { toast } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import {
  highlightScrollTargetFromRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf-highlights";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  ensureBackendDocumentOpen,
  type BackendDocumentOpenOperation,
  type EnsureBackendDocumentOpenFailureResult,
} from "./backend-document-open";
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

const EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF = {
  current: {},
} satisfies RefObject<Record<string, string>>;

interface UseDocumentHighlightActionsOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  localUploadBackendDocumentIdsRef?: RefObject<Record<string, string>>;
  openBackendDocument: BackendDocumentOpenOperation;
  projectDocumentsRef: RefObject<DocumentRead[]>;
  scrollRef: RefObject<ScrollCapability | null>;
  setAdapterActiveDocument: (documentId: string | null) => void;
  setDocumentHighlightRefs: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

export function useDocumentHighlightActions({
  annotationRef,
  clearDocumentHighlights,
  docManagerRef,
  localUploadBackendDocumentIdsRef = EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF,
  openBackendDocument,
  projectDocumentsRef,
  scrollRef,
  setAdapterActiveDocument,
  setDocumentHighlightRefs,
  viewerDocumentsRef,
}: UseDocumentHighlightActionsOptions) {
  const toastBackendOpenFailure = useCallback(
    (failure: EnsureBackendDocumentOpenFailureResult) => {
      switch (failure.reason) {
        case "viewer-unavailable":
          toast.error("PDF viewer is still initializing.");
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
        lookup: {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
        openBackendDocument,
        projectDocuments: projectDocumentsRef.current,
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
      localUploadBackendDocumentIdsRef,
      openBackendDocument,
      projectDocumentsRef,
      scrollDocumentToPage,
      setAdapterActiveDocument,
      setDocumentHighlightRefs,
      toastBackendOpenFailure,
      viewerDocumentsRef,
    ],
  );

  return {
    highlightBackendDocumentRegions,
  };
}
