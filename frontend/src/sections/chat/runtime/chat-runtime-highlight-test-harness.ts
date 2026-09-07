import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { PendingSelectionEntry } from "@/providers/selection";
import { TransientHighlightController } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import { createVisibleAnnotationAdapter } from "@/sections/pdf-viewer/highlights/transient-highlight-test-utils";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";

export const FIXTURE_BACKEND_DOCUMENT_ID = "fixture-backend-document";
export const FIXTURE_VIEWER_DOCUMENT_ID = "fixture-viewer-document";
export const FIXTURE_REGIONS = [
  { page_index: 0, bbox_2d: [0, 0, 10, 10] },
] satisfies DrawableHighlightRegion[];

export const fixtureViewerState: ViewerState = {
  activeDocumentId: FIXTURE_VIEWER_DOCUMENT_ID,
  documents: {
    [FIXTURE_VIEWER_DOCUMENT_ID]: createLocalUploadViewerDocumentSnapshot({
      error: null,
      name: "fixture.pdf",
      status: "loaded",
      viewerId: FIXTURE_VIEWER_DOCUMENT_ID,
    }),
  },
  openDocumentIds: [FIXTURE_VIEWER_DOCUMENT_ID],
};

export const fixtureViewerIdentity = createViewerIdentityTestResolver({
  getLocalUploadBackendDocumentIds: () => ({
    [FIXTURE_VIEWER_DOCUMENT_ID]: FIXTURE_BACKEND_DOCUMENT_ID,
  }),
  getViewerState: () => fixtureViewerState,
});

export type ChatRuntimeHighlightOwnerHarness = Readonly<{
  controller: TransientHighlightController;
  ownerRefs: (
    owner: PendingSelectionEntry["highlightOwner"],
  ) => ViewerHighlightAnnotationRef[];
  visibleRefs: () => ViewerHighlightAnnotationRef[];
}>;

export function createChatRuntimeHighlightOwnerHarness(): ChatRuntimeHighlightOwnerHarness {
  const visibleAnnotations = createVisibleAnnotationAdapter();
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotations.adapter,
    initialOpenDocumentIds: fixtureViewerState.openDocumentIds,
    viewerIdentity: fixtureViewerIdentity,
  });
  return {
    controller,
    ownerRefs: (owner) =>
      controller.getTransientHighlightRefs(FIXTURE_VIEWER_DOCUMENT_ID, owner),
    visibleRefs: () =>
      visibleAnnotations.visibleRefsFor(FIXTURE_VIEWER_DOCUMENT_ID),
  };
}
