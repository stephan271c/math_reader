import type { RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  AnnotationAutosaveAdapterPort,
  PdfAnnotationEvent,
} from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { useAnnotationAutosave } from "./use-annotation-autosave";

export function usePdfViewerAnnotationController({
  annotationAutosavePort,
  apiUrl,
  clearDocumentHighlights,
  handleAnnotationEventRef,
  highlightRefs,
  restoreDocumentHighlights,
  viewerIdentity,
  viewerState,
}: {
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
  apiUrl: string;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  handleAnnotationEventRef: RefObject<
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => void
  >;
  highlightRefs: RefObject<Record<string, ViewerHighlightAnnotationRef[]>>;
  restoreDocumentHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
  const { handleAnnotationEvent } = useAnnotationAutosave({
    annotationAutosavePort,
    apiUrl,
    clearDocumentHighlights,
    highlightRefs,
    restoreDocumentHighlights,
    viewerIdentity,
    viewerState,
  });

  handleAnnotationEventRef.current = handleAnnotationEvent;
}
