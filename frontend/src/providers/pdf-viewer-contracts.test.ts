import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { act, render, waitFor } from "@testing-library/react";
import {
  createElement,
  createRef,
  useEffect,
  useMemo,
  useSyncExternalStore,
  type ReactNode,
} from "react";

import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { type PdfViewerAdapterRuntimeValue } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { PdfViewerAdapterProvider } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-provider";
import { createPdfViewerRuntimeStore } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import { PdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-context";
import { PdfViewerHighlightRuntime } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import type { PdfViewerUploadContextValue } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { PdfViewerUploadRuntimeProviders } from "@/sections/pdf-viewer/upload/pdf-viewer-upload-runtime";
import {
  WorkspaceScopeHarness,
  createQueryClient,
  documentFixture,
  initialData,
} from "@/sections/workspace/workspace-scope-test-support";
import { WorkspaceArtifactProvider } from "@/sections/workspace/workspace-artifact-context";

const DOCUMENT_ID = "doc-active";
const PROJECT_ID = "project-1";

function StoreBackedAdapter({
  children,
  createdAnnotations,
  store,
}: {
  children?: ReactNode;
  createdAnnotations: Array<{ pageIndex: number; viewerDocumentId: string }>;
  store: ReturnType<typeof createPdfViewerRuntimeStore>;
}) {
  const snapshot = useSyncExternalStore(
    store.subscribe,
    store.getSnapshot,
    store.getSnapshot,
  );
  const adapter = useMemo<PdfViewerAdapterRuntimeValue>(() => {
    const openDocument: PdfViewerAdapterRuntimeValue["actions"]["openDocument"] =
      async (document) => {
        store.openDocumentSnapshot(
          createProjectViewerDocumentSnapshot({
            error: null,
            id: document.id,
            name: document.title,
            status: "loaded",
          }),
          [document.id],
        );
      };
    return {
      annotationCapabilityRevision: 1,
      annotationAutosavePort: {
        getAutosaveHandle: () => null,
        registerFlushHandler: () => () => undefined,
      },
      actions: {
        activateDocument: store.setActiveDocument,
        closeDocument: async (viewerDocumentId) =>
          store.closeDocument(viewerDocumentId),
        isDocumentOpen: (viewerDocumentId) =>
          store
            .getSnapshot()
            .viewerState.openDocumentIds.includes(viewerDocumentId),
        openBackendDocument: openDocument,
        openBackendDocumentForHydration: openDocument,
        openDocument,
        openLocalBuffer: async ({ tempId }) => tempId,
      },
      citationHighlightPort: {
        activateViewerDocument: (viewerDocumentId) => {
          store.setActiveDocument(viewerDocumentId);
          return true;
        },
        isViewerDocumentAvailable: (viewerDocumentId) =>
          store
            .getSnapshot()
            .viewerState.openDocumentIds.includes(viewerDocumentId),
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
        getCurrentPageByDocument: () =>
          store.getSnapshot().currentPageByDocument,
        getViewerSnapshot: store.getSnapshot,
        getViewerState: () => store.getSnapshot().viewerState,
      },
      snapshot,
      transientAnnotationPort: {
        createAnnotation: (viewerDocumentId, pageIndex) => {
          createdAnnotations.push({ pageIndex, viewerDocumentId });
          return true;
        },
        purgeAnnotation: () => true,
      },
      viewerMount: {
        enabled: false,
        mountKey: "provider-contract-test",
        onViewerReady: () => undefined,
        viewerRef: createRef<PDFViewerRef | null>(),
      },
    };
  }, [createdAnnotations, snapshot, store]);
  // eslint-disable-next-line react/no-children-prop -- createElement's provider type requires children in the props object.
  return createElement(PdfViewerAdapterProvider, { value: adapter, children });
}

test("production identity and highlight runtimes follow adapter document state", async (t) => {
  const store = createPdfViewerRuntimeStore();
  const createdAnnotations: Array<{
    pageIndex: number;
    viewerDocumentId: string;
  }> = [];
  const queryClient = createQueryClient(
    initialData({ projectDocuments: [documentFixture(DOCUMENT_ID)] }),
  );
  const uploadFacade: PdfViewerUploadContextValue = {
    localUploadRowStateByViewerId: {},
    importLocalDocument: async () => undefined,
    retryUpload: () => undefined,
  };
  let latest:
    | {
        document: ReturnType<typeof usePdfViewerDocument>;
        highlights: ReturnType<typeof usePdfViewerHighlights>;
        identity: ReturnType<typeof usePdfViewerIdentityRuntime>;
      }
    | undefined;

  function Probe() {
    const document = usePdfViewerDocument();
    const highlights = usePdfViewerHighlights();
    const identity = usePdfViewerIdentityRuntime();
    useEffect(() => {
      latest = { document, highlights, identity };
    }, [document, highlights, identity]);
    return null;
  }

  const view = render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: `projectId=${PROJECT_ID}`,
        queryClient,
      },
      createElement(
        StoreBackedAdapter,
        { createdAnnotations, store },
        createElement(
          PdfViewerUploadRuntimeProviders,
          { localUploadBackendDocumentIds: {}, uploadFacade },
          createElement(
            WorkspaceArtifactProvider,
            { projectId: PROJECT_ID },
            createElement(
              PdfViewerIdentityRuntime,
              null,
              createElement(
                PdfViewerHighlightRuntime,
                null,
                createElement(Probe),
              ),
            ),
          ),
        ),
      ),
    ),
  );
  t.after(() => view.unmount());

  await waitFor(() => assert.ok(latest));
  assert.deepEqual(latest!.document.viewerState.openDocumentIds, []);
  assert.equal(
    latest!.identity.backendDocumentIdForViewerId(DOCUMENT_ID),
    null,
  );

  act(() => {
    store.openDocumentSnapshot(
      createProjectViewerDocumentSnapshot({
        error: null,
        id: DOCUMENT_ID,
        name: "Document.pdf",
        status: "loaded",
      }),
      [DOCUMENT_ID],
    );
    store.setActiveDocument(DOCUMENT_ID);
  });
  await waitFor(() =>
    assert.deepEqual(latest?.document.viewerState.openDocumentIds, [
      DOCUMENT_ID,
    ]),
  );
  assert.equal(
    latest!.identity.backendDocumentIdForViewerId(DOCUMENT_ID),
    DOCUMENT_ID,
  );

  assert.equal(
    await latest!.highlights.highlightBackendDocumentRegions(DOCUMENT_ID, [
      { bbox_2d: [1, 2, 3, 4], page_index: 0 },
    ]),
    true,
  );
  assert.deepEqual(createdAnnotations, [
    { pageIndex: 0, viewerDocumentId: DOCUMENT_ID },
  ]);

  await act(async () => {
    await latest!.document.closeDocument(DOCUMENT_ID);
  });
  await waitFor(() =>
    assert.deepEqual(latest?.document.viewerState.openDocumentIds, []),
  );
  assert.equal(
    latest!.identity.backendDocumentIdForViewerId(DOCUMENT_ID),
    null,
  );
});
