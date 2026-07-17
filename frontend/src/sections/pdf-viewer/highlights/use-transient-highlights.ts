import { useEffect, useLayoutEffect, useState } from "react";

import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  TransientHighlightController,
  type ClearTransientHighlightOwner,
  type ReplaceTransientHighlightOwner,
  type WithTransientHighlightsSuspended,
} from "./transient-highlight-controller";

interface UseTransientHighlightsOptions {
  annotationPort: TransientAnnotationAdapterPort;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}

export type {
  ClearTransientHighlightOwner,
  ReplaceTransientHighlightOwner,
  WithTransientHighlightsSuspended,
};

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
  useEffect(() => {
    controller.startLifetime(initialOpenDocumentIds);
    return () => controller.dispose();
  }, [controller, initialOpenDocumentIds]);
  useEffect(() => {
    controller.reconcileOpenDocuments(viewerState.openDocumentIds);
  }, [controller, viewerState.openDocumentIds]);

  return controller;
}
