import { useEffect, useLayoutEffect, useState } from "react";

import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  TransientHighlightController,
  type ClearTransientHighlightOwner,
  type ReplaceTransientHighlightOwner,
} from "./transient-highlight-controller";

interface UseTransientHighlightsOptions {
  annotationPort: TransientAnnotationAdapterPort;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}

export type { ClearTransientHighlightOwner, ReplaceTransientHighlightOwner };

export function useTransientHighlights({
  annotationPort,
  viewerIdentity,
  viewerState,
}: UseTransientHighlightsOptions) {
  const [initialOpenDocumentIds] = useState(() => viewerState.openDocumentIds);
  const [controller] = useState(
    () =>
      new TransientHighlightController({
        annotationPort,
        initialOpenDocumentIds: viewerState.openDocumentIds,
        viewerIdentity,
      }),
  );

  useLayoutEffect(() => {
    controller.updatePorts({ annotationPort, viewerIdentity });
  }, [annotationPort, controller, viewerIdentity]);
  // Restart the controller before descendant effects restore their highlights.
  // This also holds during StrictMode and development effect replay.
  useLayoutEffect(() => {
    controller.startLifetime(initialOpenDocumentIds);
    return () => controller.dispose();
  }, [controller, initialOpenDocumentIds]);
  useEffect(() => {
    controller.reconcileOpenDocuments(viewerState.openDocumentIds);
  }, [controller, viewerState.openDocumentIds]);

  return controller;
}
