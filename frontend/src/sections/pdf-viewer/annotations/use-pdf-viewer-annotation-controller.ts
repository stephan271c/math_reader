import type { RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  AnnotationAutosaveAdapterPort,
  PdfAnnotationEvent,
} from "@/sections/pdf-viewer/adapter/types";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { useAnnotationAutosave } from "./use-annotation-autosave";

export function usePdfViewerAnnotationController({
  annotationAutosavePort,
  apiUrl,
  clearDocumentHighlights,
  getViewerDocuments,
  handleAnnotationEventRef,
  highlightRefs,
  localUploadBackendDocumentIdsRef,
  restoreDocumentHighlights,
  viewerState,
}: {
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  getViewerDocuments: () => ViewerState["documents"];
  handleAnnotationEventRef: RefObject<
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => void
  >;
  highlightRefs: RefObject<Record<string, ViewerHighlightAnnotationRef[]>>;
  localUploadBackendDocumentIdsRef: RefObject<Record<string, string>>;
  restoreDocumentHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  viewerState: ViewerState;
}) {
  const { handleAnnotationEvent } = useAnnotationAutosave({
    annotationAutosavePort,
    apiUrl,
    clearDocumentHighlights,
    getViewerDocuments,
    highlightRefs,
    localUploadBackendDocumentIdsRef,
    restoreDocumentHighlights,
    viewerState,
  });

  handleAnnotationEventRef.current = handleAnnotationEvent;
}
