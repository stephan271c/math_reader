import { useCallback } from "react";
import { toast } from "sonner";

import {
  highlightScrollTargetFromRegions,
  type DrawableHighlightRegion,
} from "@/lib/pdf-highlights";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { CitationHighlightAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import { toastablePdfAdapterError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import { TRANSIENT_HIGHLIGHT_CONTENTS } from "./transient-highlights";
import type { ReplaceDocumentHighlights } from "./use-transient-highlights";

interface UseDocumentHighlightActionsOptions {
  adapter: CitationHighlightAdapterPort;
  ensureBackendDocumentOpen: (backendDocumentId: string) => Promise<void>;
  replaceDocumentHighlights: ReplaceDocumentHighlights;
  viewerIdentity: ViewerDocumentIdentityResolver;
}

export function useDocumentHighlightActions({
  adapter,
  ensureBackendDocumentOpen,
  replaceDocumentHighlights,
  viewerIdentity,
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
        return false;
      }
      const viewerDocumentId =
        viewerIdentity.openViewerDocumentIdForBackendId(backendDocumentId);
      if (!viewerDocumentId) {
        return false;
      }

      if (!adapter.isViewerDocumentAvailable(viewerDocumentId)) {
        toast.error("Document is not available in the PDF viewer.");
        return false;
      }

      const scrollToFirstPage = () => {
        if (firstPageIndex !== undefined) {
          adapter.scrollToPage(
            viewerDocumentId,
            firstPageIndex,
            scrollTargetOptions,
          );
        }
      };

      const activated = adapter.activateViewerDocument(viewerDocumentId);
      if (!activated) {
        return false;
      }

      let replaced: boolean;
      try {
        replaced = replaceDocumentHighlights(viewerDocumentId, regions, {
          contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
        });
      } catch {
        scrollToFirstPage();
        toast.error("PDF annotations are still initializing.", {
          description:
            "Please try again after the PDF viewer finishes updating.",
        });
        return false;
      }
      if (!replaced) {
        scrollToFirstPage();
        toast.error("PDF annotations are still initializing.");
        return false;
      }

      if (!regions.length) {
        if (firstPageIndex !== undefined) {
          scrollToFirstPage();
          toast.warning("No usable highlight geometry was available.");
          return true;
        }
        toast.error("No usable highlight geometry was available.");
        return true;
      }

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
          refCount: new Set(regions.map((region) => region.page_index)).size,
        };
      }
      if (firstPageIndex !== undefined) {
        scrollToFirstPage();
      }
      return true;
    },
    [
      adapter,
      ensureBackendDocumentOpen,
      replaceDocumentHighlights,
      viewerIdentity,
    ],
  );

  return {
    highlightBackendDocumentRegions,
  };
}
