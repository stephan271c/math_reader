import "@/test/dom-test-setup";

import assert from "node:assert/strict";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { TransientHighlightController } from "./transient-highlight-controller";
import { createVisibleAnnotationAdapter } from "./transient-highlight-test-utils";
import {
  SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
  type TransientHighlightOwnerKey,
} from "./transient-highlights";

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((promiseResolve) => {
    resolve = promiseResolve;
  });
  return { promise, resolve };
}

function createController(documentIds: string[]) {
  const viewerState = {
    activeDocumentId: documentIds[0] ?? null,
    openDocumentIds: documentIds,
    documents: Object.fromEntries(
      documentIds.map((documentId) => [
        documentId,
        createProjectViewerDocumentSnapshot({
          id: documentId,
          name: `${documentId}.pdf`,
          status: "loaded" as const,
          error: null,
        }),
      ]),
    ),
  };
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter();
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: documentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  return { controller, visibleAnnotationAdapter };
}

function replaceOwner(
  controller: TransientHighlightController,
  documentId: string,
  regions: DrawableHighlightRegion[],
  ownerKey: TransientHighlightOwnerKey = SELECTION_PREVIEW_HIGHLIGHT_OWNER,
) {
  return controller.replaceTransientHighlightOwner(
    documentId,
    ownerKey,
    regions,
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );
}

function seed(controller: TransientHighlightController, documentId: string) {
  assert.deepEqual(
    replaceOwner(controller, documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    { status: "applied" },
  );
  const [ref] = controller.getTransientHighlightRefs(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  );
  assert.ok(ref);
  return ref;
}

export { createController, deferred, replaceOwner, seed };
