import { useCallback, useMemo } from "react";
import type { RefObject } from "react";

import {
  backendDocumentIdForViewerId as selectBackendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { PdfViewerGeometryContextValue } from "./pdf-viewer-geometry-context";

export function usePdfViewerGeometryController({
  activeViewerDocumentId,
  getViewerDocuments,
  geometry,
  localUploadBackendDocumentIdsRef,
}: {
  activeViewerDocumentId: string | null;
  getViewerDocuments: () => ViewerState["documents"];
  geometry: Omit<
    PdfViewerGeometryContextValue,
    "activeViewerDocumentId" | "backendDocumentIdForViewerId"
  >;
  localUploadBackendDocumentIdsRef: RefObject<Record<string, string>>;
}): PdfViewerGeometryContextValue {
  const backendDocumentIdForViewerId = useCallback(
    (viewerDocumentId: string) =>
      selectBackendDocumentIdForViewerId(
        { documents: getViewerDocuments() },
        viewerDocumentId,
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      ),
    [getViewerDocuments, localUploadBackendDocumentIdsRef],
  );

  return useMemo(
    () => ({
      ...geometry,
      activeViewerDocumentId,
      backendDocumentIdForViewerId,
    }),
    [activeViewerDocumentId, backendDocumentIdForViewerId, geometry],
  );
}
