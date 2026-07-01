import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  AnnotationAutosaveAdapterPort,
  PdfAnnotationEvent,
} from "@/sections/pdf-viewer/adapter/types";
import { usePdfAdapterAnnotationHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { WithTransientHighlightsSuspended } from "@/sections/pdf-viewer/highlights/use-transient-highlights";
import { useAnnotationAutosave } from "./use-annotation-autosave";

export function usePdfViewerAnnotationController({
  annotationAutosavePort,
  apiUrl,
  registerAnnotationHandler,
  viewerIdentity,
  viewerState,
  withTransientHighlightsSuspended,
}: {
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
  apiUrl: string;
  registerAnnotationHandler: (
    handler: (
      event: PdfAnnotationEvent,
      fallbackDocumentId?: string | null,
    ) => void,
  ) => () => void;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
  withTransientHighlightsSuspended: WithTransientHighlightsSuspended;
}) {
  const { handleAnnotationEvent } = useAnnotationAutosave({
    annotationAutosavePort,
    apiUrl,
    viewerIdentity,
    viewerState,
    withTransientHighlightsSuspended,
  });

  usePdfAdapterAnnotationHandlerRegistration(
    registerAnnotationHandler,
    handleAnnotationEvent,
  );
}
