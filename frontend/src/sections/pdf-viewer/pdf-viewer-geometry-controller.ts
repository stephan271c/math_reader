import { useMemo } from "react";

import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";
import type { PdfViewerGeometryContextValue } from "./pdf-viewer-geometry-context";

export function usePdfViewerGeometryController({
  activeViewerDocumentId,
  geometry,
  viewerIdentity,
}: {
  activeViewerDocumentId: string | null;
  geometry: Omit<
    PdfViewerGeometryContextValue,
    "activeViewerDocumentId" | "backendDocumentIdForViewerId"
  >;
  viewerIdentity: ViewerDocumentIdentityResolver;
}): PdfViewerGeometryContextValue {
  return useMemo(
    () => ({
      ...geometry,
      activeViewerDocumentId,
      backendDocumentIdForViewerId: viewerIdentity.backendDocumentIdForViewerId,
    }),
    [activeViewerDocumentId, geometry, viewerIdentity],
  );
}
