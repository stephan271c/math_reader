import { useCallback, useMemo } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import { useLatestRef } from "@/hooks/use-latest-ref";
import type {
  ViewerState,
} from "@/lib/pdf-viewer-state";
import type {
  CitationHighlightAdapterPort,
  TransientAnnotationAdapterPort,
} from "@/sections/pdf-viewer/adapter/types";
import { ensureBackendDocumentOpen as ensureBackendDocumentOpenById } from "./ensure-backend-document-open";
import { useDocumentHighlightActions } from "./use-document-highlight-actions";
import { useTransientHighlights } from "./use-transient-highlights";
import type { PdfViewerHighlightContextValue } from "../pdf-viewer-highlight-context";

export function usePdfViewerHighlightController({
  citationHighlightPort,
  getViewerDocuments,
  getViewerState,
  localUploadBackendDocumentIdsRef,
  openBackendDocument,
  projectDocuments,
  transientAnnotationPort,
  viewerState,
}: {
  citationHighlightPort: CitationHighlightAdapterPort;
  getViewerDocuments: () => ViewerState["documents"];
  getViewerState: () => ViewerState;
  localUploadBackendDocumentIdsRef: React.RefObject<Record<string, string>>;
  openBackendDocument: (document: DocumentRead) => Promise<void>;
  projectDocuments: DocumentRead[];
  transientAnnotationPort: TransientAnnotationAdapterPort;
  viewerState: ViewerState;
}) {
  const projectDocumentsRef = useLatestRef(projectDocuments);
  const transientHighlights = useTransientHighlights({
    annotationPort: transientAnnotationPort,
    getViewerDocuments,
    localUploadBackendDocumentIdsRef,
    viewerState,
  });

  const ensureBackendDocumentOpen = useCallback(
    (backendDocumentId: string) =>
      ensureBackendDocumentOpenById({
        backendDocumentId,
        getViewerState,
        lookup: {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
        openBackendDocument,
        projectDocuments: projectDocumentsRef.current,
      }),
    [
      getViewerState,
      localUploadBackendDocumentIdsRef,
      openBackendDocument,
      projectDocumentsRef,
    ],
  );

  const getViewerBackendLookup = useCallback(
    () => ({
      localUploadBackendDocumentIds: localUploadBackendDocumentIdsRef.current,
    }),
    [localUploadBackendDocumentIdsRef],
  );

  const { highlightBackendDocumentRegions } = useDocumentHighlightActions({
    adapter: citationHighlightPort,
    clearDocumentHighlights: transientHighlights.clearDocumentHighlights,
    ensureBackendDocumentOpen,
    getViewerBackendLookup,
    getViewerState,
    setDocumentHighlightRefs: transientHighlights.setDocumentHighlightRefs,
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
    ...transientHighlights,
    facade,
  };
}
