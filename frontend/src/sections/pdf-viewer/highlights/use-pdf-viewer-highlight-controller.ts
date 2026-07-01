import { useCallback, useMemo } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import { useLatestRef } from "@/hooks/use-latest-ref";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  CitationHighlightAdapterPort,
  TransientAnnotationAdapterPort,
} from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import { ensureBackendDocumentOpen as ensureBackendDocumentOpenById } from "./ensure-backend-document-open";
import { useDocumentHighlightActions } from "./use-document-highlight-actions";
import { useTransientHighlights } from "./use-transient-highlights";
import type { PdfViewerHighlightContextValue } from "../pdf-viewer-highlight-context";

export function usePdfViewerHighlightController({
  citationHighlightPort,
  openBackendDocument,
  projectDocuments,
  transientAnnotationPort,
  viewerIdentity,
  viewerState,
}: {
  citationHighlightPort: CitationHighlightAdapterPort;
  openBackendDocument: (document: DocumentRead) => Promise<void>;
  projectDocuments: DocumentRead[];
  transientAnnotationPort: TransientAnnotationAdapterPort;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
  const projectDocumentsRef = useLatestRef(projectDocuments);
  const transientHighlights = useTransientHighlights({
    annotationPort: transientAnnotationPort,
    viewerIdentity,
    viewerState,
  });

  const ensureBackendDocumentOpen = useCallback(
    (backendDocumentId: string) =>
      ensureBackendDocumentOpenById({
        backendDocumentId,
        isBackendDocumentOpen: viewerIdentity.isBackendDocumentOpen,
        openBackendDocument,
        projectDocuments: projectDocumentsRef.current,
      }),
    [
      openBackendDocument,
      projectDocumentsRef,
      viewerIdentity,
    ],
  );

  const { highlightBackendDocumentRegions } = useDocumentHighlightActions({
    adapter: citationHighlightPort,
    clearDocumentHighlights: transientHighlights.clearDocumentHighlights,
    ensureBackendDocumentOpen,
    setDocumentHighlightRefs: transientHighlights.setDocumentHighlightRefs,
    viewerIdentity,
  });

  const facade = useMemo<PdfViewerHighlightContextValue>(
    () => ({
      clearDocumentHighlights: transientHighlights.clearDocumentHighlights,
      highlightBackendDocumentRegions,
    }),
    [
      highlightBackendDocumentRegions,
      transientHighlights.clearDocumentHighlights,
    ],
  );

  return {
    clearDocumentHighlights: transientHighlights.clearDocumentHighlights,
    facade,
    highlightOpenDocumentRegions:
      transientHighlights.highlightOpenDocumentRegions,
    withTransientHighlightsSuspended:
      transientHighlights.withTransientHighlightsSuspended,
  };
}
