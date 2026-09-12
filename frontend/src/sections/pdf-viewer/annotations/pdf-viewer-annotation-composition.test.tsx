import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { QueryClient } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { createElement, createRef, useMemo, type ReactNode } from "react";

import { queryKeys } from "@/lib/query-keys";
import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { type PdfViewerAdapterRuntimeValue } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { PdfViewerAdapterProvider } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-provider";
import {
  PdfAdapterEventBridgeContext,
  usePdfAdapterEventBridgeRuntime,
  type PdfAdapterEventBridge,
  type PdfAdapterEventBridgeRuntime,
} from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import type { AnnotationAutosaveHandle } from "@/sections/pdf-viewer/adapter/types";
import { PdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import type { PdfViewerUploadContextValue } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import { PdfViewerUploadRuntimeProviders } from "@/sections/pdf-viewer/upload/pdf-viewer-upload-runtime";
import { WorkspaceScopeHarness } from "@/sections/workspace/workspace-scope-test-support";
import { WorkspaceArtifactProvider } from "@/sections/workspace/workspace-artifact-context";
import type { AnnotationSnapshot } from "./annotation-snapshot";
import { PdfViewerAnnotationRuntime } from "./pdf-viewer-annotation-runtime";

const PROJECT_ID = "project-1";
const DOCUMENT_ID = "document-1";
const EMPTY_SNAPSHOT: AnnotationSnapshot = {
  annotations: [],
  deleted_annotation_ids: [],
  version: 1,
};
const EDITED_SNAPSHOT: AnnotationSnapshot = {
  annotations: [
    {
      annotation: {
        contents: "edited",
        id: "annotation-1",
        pageIndex: 0,
        rect: {
          origin: { x: 1, y: 2 },
          size: { height: 4, width: 3 },
        },
        type: 9,
      },
    } as never,
  ],
  deleted_annotation_ids: [],
  version: 1,
};

function EventBridgeProvider({
  children,
  onRuntime,
}: {
  children?: ReactNode;
  onRuntime: (runtime: PdfAdapterEventBridgeRuntime) => void;
}) {
  const runtime = usePdfAdapterEventBridgeRuntime();
  const bridge = useMemo<PdfAdapterEventBridge>(
    () => ({
      registerAnnotationHandler: runtime.registerAnnotationHandler,
      registerSelectionEventHandler: runtime.registerSelectionEventHandler,
    }),
    [runtime.registerAnnotationHandler, runtime.registerSelectionEventHandler],
  );
  onRuntime(runtime);
  return createElement(
    PdfAdapterEventBridgeContext.Provider,
    { value: bridge },
    children,
  );
}

function adapterFixture({
  annotationHandle,
  registerFlushHandler,
}: {
  annotationHandle: AnnotationAutosaveHandle;
  registerFlushHandler: (
    handler: (viewerDocumentId: string) => Promise<void>,
  ) => () => void;
}): PdfViewerAdapterRuntimeValue {
  const viewerState = {
    activeDocumentId: DOCUMENT_ID,
    documents: {
      [DOCUMENT_ID]: createProjectViewerDocumentSnapshot({
        error: null,
        id: DOCUMENT_ID,
        name: "Document.pdf",
        status: "loaded",
      }),
    },
    openDocumentIds: [DOCUMENT_ID],
  };
  const snapshot = { currentPageByDocument: { [DOCUMENT_ID]: 1 }, viewerState };
  return {
    annotationCapabilityRevision: 0,
    annotationAutosavePort: {
      getAutosaveHandle: () => annotationHandle,
      registerFlushHandler,
    },
    actions: {
      activateDocument: () => undefined,
      closeDocument: async () => undefined,
      isDocumentOpen: (viewerDocumentId) => viewerDocumentId === DOCUMENT_ID,
      openBackendDocument: async () => undefined,
      openBackendDocumentForHydration: async () => undefined,
      openDocument: async () => undefined,
      openLocalBuffer: async ({ tempId }) => tempId,
    },
    citationHighlightPort: {
      activateViewerDocument: () => false,
      isViewerDocumentAvailable: () => false,
      scrollToPage: () => undefined,
    },
    geometry: {
      getPageContentBounds: () => null,
      getPageRectContentPosition: () => null,
      getVisiblePageNumbers: () => [],
      getViewerLayoutElements: () => null,
      getViewerLayoutMutationTarget: () => null,
      subscribeToPdfViewportChanges: () => () => undefined,
    },
    selectionPort: { clearNativeSelection: () => false },
    selectors: {
      getCurrentPageByDocument: () => snapshot.currentPageByDocument,
      getViewerSnapshot: () => snapshot,
      getViewerState: () => viewerState,
    },
    snapshot,
    transientAnnotationPort: {
      createAnnotation: () => false,
      purgeAnnotation: () => false,
    },
    viewerMount: {
      enabled: false,
      mountKey: "annotation-composition-test",
      onViewerReady: () => undefined,
      viewerRef: createRef<PDFViewerRef | null>(),
    },
  };
}

test("adapter annotation events and Close flush reach the coordinator network boundary", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  queryClient.setQueryData(queryKeys.projects(), [
    { id: PROJECT_ID, name: "Project 1" },
  ]);
  queryClient.setQueryData(queryKeys.projectDocuments(PROJECT_ID), [
    documentFixture(DOCUMENT_ID),
  ]);
  const appliedSnapshots: AnnotationSnapshot[] = [];
  const requests: Request[] = [];
  let capturedSource = 0;
  let eventRuntime: PdfAdapterEventBridgeRuntime | undefined;
  let flushBeforeClose:
    ((viewerDocumentId: string) => Promise<void>) | undefined;

  globalThis.fetch = async (input, init) => {
    const request = new Request(input, init);
    requests.push(request.clone());
    if (request.method === "GET") {
      return Response.json(
        { revision: 0, snapshot: EMPTY_SNAPSHOT },
        { headers: { ETag: '"0"' } },
      );
    }
    if (request.method === "PUT") {
      return new Response(null, { headers: { ETag: '"1"' }, status: 204 });
    }
    throw new Error(`Unexpected annotation request: ${request.method}`);
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  });

  const annotationHandle: AnnotationAutosaveHandle = {
    applySnapshot: async (_viewerDocumentId, snapshot) => {
      appliedSnapshots.push(snapshot);
    },
    captureSourceAnnotations: async () => {
      capturedSource += 1;
    },
    resetDocument: () => undefined,
    serializeSnapshot: async () => EDITED_SNAPSHOT,
  };
  const adapter = adapterFixture({
    annotationHandle,
    registerFlushHandler: (handler) => {
      flushBeforeClose = handler;
      return () => {
        if (flushBeforeClose === handler) flushBeforeClose = undefined;
      };
    },
  });
  const initialSearchParams = `projectId=${PROJECT_ID}`;
  const uploadFacade: PdfViewerUploadContextValue = {
    localUploadRowStateByViewerId: {},
    importLocalDocument: async () => undefined,
    retryUpload: () => undefined,
  };
  const view = render(
    createElement(
      WorkspaceScopeHarness,
      { initialSearchParams, queryClient },
      createElement(
        EventBridgeProvider,
        {
          onRuntime: (runtime) => {
            eventRuntime = runtime;
          },
        },
        createElement(
          PdfViewerAdapterProvider,
          { value: adapter },
          createElement(
            PdfViewerUploadRuntimeProviders,
            {
              localUploadBackendDocumentIds: {},
              uploadFacade,
            },
            createElement(
              WorkspaceArtifactProvider,
              { projectId: PROJECT_ID },
              createElement(
                PdfViewerIdentityRuntime,
                null,
                createElement(PdfViewerAnnotationRuntime),
              ),
            ),
          ),
        ),
      ),
    ),
  );
  t.after(() => view.unmount());

  assert.ok(eventRuntime);
  assert.ok(flushBeforeClose);
  act(() => {
    eventRuntime!.handleAnnotationEvent({
      documentId: DOCUMENT_ID,
      type: "loaded",
    });
  });
  await waitFor(() => assert.equal(appliedSnapshots.length, 1));
  assert.equal(capturedSource, 1);

  act(() => {
    eventRuntime!.handleAnnotationEvent({
      documentId: DOCUMENT_ID,
      type: "changed",
    });
  });
  await act(async () => {
    await flushBeforeClose!(DOCUMENT_ID);
  });

  assert.deepEqual(
    requests.map((request) => ({
      method: request.method,
      pathname: new URL(request.url).pathname,
    })),
    [
      {
        method: "GET",
        pathname: "/api/v1/documents/document-1/annotations",
      },
      {
        method: "PUT",
        pathname: "/api/v1/documents/document-1/annotations",
      },
    ],
  );
  assert.deepEqual(await requests[1]!.json(), {
    expected_revision: 0,
    snapshot: EDITED_SNAPSHOT,
  });
});
