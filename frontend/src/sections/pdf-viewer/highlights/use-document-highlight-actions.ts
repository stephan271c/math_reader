import { useCallback, useLayoutEffect } from "react";
import { toast } from "sonner";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import { toastablePdfAdapterError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import type { CitationHighlightAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import {
  type DocumentHighlightFocusReservation,
  type DocumentHighlightFailure,
  TransientHighlightController,
} from "./transient-highlight-controller";

interface UseDocumentHighlightActionsOptions {
  adapter: CitationHighlightAdapterPort;
  controller: TransientHighlightController;
  ensureBackendDocumentOpen: (backendDocumentId: string) => Promise<void>;
}

function reportDocumentHighlightFailure(
  failure: DocumentHighlightFailure,
): void {
  switch (failure.kind) {
    case "document-open-failed": {
      const toastError = toastablePdfAdapterError(failure.cause);
      toast.error(toastError.title, { description: toastError.description });
      return;
    }
    case "viewer-document-unavailable":
      toast.error("Document is not available in the PDF viewer.");
      return;
    case "annotation-unavailable":
      toast.error("PDF annotations are still initializing.", {
        description: failure.cause
          ? "Please try again after the PDF viewer finishes updating."
          : undefined,
      });
      return;
    case "no-geometry":
      if (failure.scrollable) {
        toast.warning("No usable highlight geometry was available.");
      } else {
        toast.error("No usable highlight geometry was available.");
      }
  }
}

export function useDocumentHighlightActions({
  adapter,
  controller,
  ensureBackendDocumentOpen,
}: UseDocumentHighlightActionsOptions) {
  useLayoutEffect(() => {
    controller.updateFocusPorts({ adapter, ensureBackendDocumentOpen });
  }, [adapter, controller, ensureBackendDocumentOpen]);

  const navigateBackendDocumentRegions = useCallback(
    (
      backendDocumentId: string,
      regions: DrawableHighlightRegion[],
      options?: {
        focusReservation?: DocumentHighlightFocusReservation;
        pageIndices?: number[];
      },
    ) =>
      controller.navigateBackendDocumentRegions({
        backendDocumentId,
        regions,
        options,
        focusReservation: options?.focusReservation,
        focusPorts: {
          adapter,
          ensureBackendDocumentOpen,
          reportFailure: reportDocumentHighlightFailure,
        },
      }),
    [adapter, controller, ensureBackendDocumentOpen],
  );

  const highlightBackendDocumentRegions = useCallback(
    async (
      backendDocumentId: string,
      regions: DrawableHighlightRegion[],
      options?: {
        focusReservation?: DocumentHighlightFocusReservation;
        navigationPageIndices?: number[];
        navigationRegions?: DrawableHighlightRegion[];
        pageIndices?: number[];
      },
    ) => {
      const outcome = await controller.highlightBackendDocumentRegions({
        backendDocumentId,
        focusPorts: {
          adapter,
          ensureBackendDocumentOpen,
          reportFailure: reportDocumentHighlightFailure,
        },
        focusReservation: options?.focusReservation,
        options: {
          navigationPageIndices: options?.navigationPageIndices,
          navigationRegions: options?.navigationRegions,
          pageIndices: options?.pageIndices,
        },
        regions,
      });
      return outcome.status === "applied";
    },
    [adapter, controller, ensureBackendDocumentOpen],
  );

  return {
    navigateBackendDocumentRegions,
    highlightBackendDocumentRegions,
    reserveDocumentHighlightFocus: controller.reserveDocumentHighlightFocus,
  };
}
