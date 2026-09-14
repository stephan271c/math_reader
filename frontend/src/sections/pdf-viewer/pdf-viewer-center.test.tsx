import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import {
  createElement,
  useRef,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";

import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { SelectionProvider } from "@/providers/selection";
import { PdfViewerCenter } from "@/sections/pdf-viewer/pdf-viewer-center";
import { EmbedPdfViewerMountContext } from "@/sections/pdf-viewer/adapter/embedpdf-viewer-mount-context";
import {
  PdfViewerDocumentContext,
  type PdfViewerDocumentContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { PdfViewerGeometryContext } from "@/sections/pdf-viewer/pdf-viewer-geometry-context";
import {
  PdfViewerSelectionContext,
  type PdfViewerSelectionContextValue,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import {
  PdfViewerUploadContext,
  type PdfViewerUploadContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import {
  PdfWorkspaceHydrationFailureContext,
  type PdfWorkspaceHydrationFailureView,
} from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-failure-context";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope-provider";
import { installWorkspaceQueryFixture } from "@/test/workspace-query-fixture";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;
const EMPTY_VIEWER_STATE: PdfViewerDocumentContextValue["viewerState"] = {
  activeDocumentId: null,
  documents: {},
  openDocumentIds: [],
};
const OPEN_VIEWER_STATE: PdfViewerDocumentContextValue["viewerState"] = {
  activeDocumentId: "document-a",
  documents: {
    "document-a": createProjectViewerDocumentSnapshot({
      error: null,
      id: "document-a",
      name: "Document A",
      status: "loaded",
    }),
  },
  openDocumentIds: ["document-a"],
};
const FAILURE: PdfWorkspaceHydrationFailureView = {
  error: new Error("The restored PDF could not be opened."),
  retry: () => true,
  targetKey: "target-a",
};
const EMPTY_SELECTION: PdfViewerSelectionContextValue = {
  acknowledgeActiveThreadSelectionHandoff: () => undefined,
  activeThreadSelectionHandoff: null,
  addDraftToContext: () => null,
  openPendingSelectionComment: async () => ({ status: "unavailable" as const }),
  deletePendingSelectionComment: () => undefined,
  getPendingSelectionSourceRects: () => [],
  handoffPendingEntries: () => undefined,
  removePendingEntries: () => undefined,
  viewerSelectionDraft: null,
};

function CenterHarness({
  failure,
  importLocalDocument = async () => undefined,
  viewerState,
}: {
  failure: PdfWorkspaceHydrationFailureView | null;
  importLocalDocument?: PdfViewerUploadContextValue["importLocalDocument"];
  viewerState: PdfViewerDocumentContextValue["viewerState"];
}) {
  const [queryClient] = useState(() => {
    const client = new QueryClient({
      defaultOptions: {
        mutations: { gcTime: Infinity, retry: false },
        queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
      },
    });
    installWorkspaceQueryFixture(client, {
      activeProjectId: "project-a",
      apiUrl: "http://api.test",
      projectDocuments: [],
      projects: [{ id: "project-a", name: "Project A" }],
    });
    return client;
  });
  const [searchParams] = useState(
    () => new URLSearchParams("projectId=project-a"),
  );
  const viewerRef = useRef<PDFViewerRef>(null);
  const documentValue: PdfViewerDocumentContextValue = {
    activateDocument: () => undefined,
    closeDocument: async () => undefined,
    currentPageByDocument: {},
    getViewerSnapshot: () => ({ currentPageByDocument: {}, viewerState }),
    isDocumentOpen: (documentId) =>
      viewerState.openDocumentIds.includes(documentId),
    openDocument: async () => undefined,
    openDocumentForHydration: async () => undefined,
    viewerIdentity: {
      backendDocumentIdForViewerId: (documentId) => documentId,
      openViewerDocumentIdForBackendId: (documentId) =>
        viewerState.openDocumentIds.includes(documentId) ? documentId : null,
    },
    viewerState,
  };

  return (
    <OptionalChildrenNuqsTestingAdapter hasMemory searchParams={searchParams}>
      <QueryClientProvider client={queryClient}>
        <SearchParamsContext.Provider value={searchParams}>
          <WorkspaceScopeProvider>
            <WorkspaceNavigationProvider>
              <PdfViewerDocumentContext.Provider value={documentValue}>
                <PdfViewerUploadContext.Provider
                  value={{
                    localUploadRowStateByViewerId: {},
                    importLocalDocument,
                    retryUpload: () => undefined,
                  }}
                >
                  <PdfViewerGeometryContext.Provider
                    value={{
                      activeViewerDocumentId: viewerState.activeDocumentId,
                      backendDocumentIdForViewerId: (documentId) => documentId,
                      getPageContentBounds: () => null,
                      getPageRectContentPosition: () => null,
                      getVisiblePageNumbers: () => [1],
                      getViewerLayoutElements: () => null,
                      getViewerLayoutMutationTarget: () => null,
                      subscribeToPdfViewportChanges: () => () => undefined,
                    }}
                  >
                    <PdfViewerSelectionContext.Provider value={EMPTY_SELECTION}>
                      <EmbedPdfViewerMountContext.Provider
                        value={{
                          enabled: viewerState.openDocumentIds.length > 0,
                          mountKey: "test-viewer",
                          // EmbedPDF has no registry in jsdom; Chromium covers its ready path.
                          onViewerReady: undefined as never,
                          viewerRef,
                        }}
                      >
                        <PdfWorkspaceHydrationFailureContext.Provider
                          value={failure}
                        >
                          <SelectionProvider scope={{ projectId: "project-a" }}>
                            <PdfViewerCenter />
                          </SelectionProvider>
                        </PdfWorkspaceHydrationFailureContext.Provider>
                      </EmbedPdfViewerMountContext.Provider>
                    </PdfViewerSelectionContext.Provider>
                  </PdfViewerGeometryContext.Provider>
                </PdfViewerUploadContext.Provider>
              </PdfViewerDocumentContext.Provider>
            </WorkspaceNavigationProvider>
          </WorkspaceScopeProvider>
        </SearchParamsContext.Provider>
      </QueryClientProvider>
    </OptionalChildrenNuqsTestingAdapter>
  );
}

function requireInteractionLayer(container: HTMLElement): HTMLElement {
  const layer = container.querySelector<HTMLElement>(
    '[data-testid="pdf-viewer-interaction-layer"]',
  );
  assert.ok(layer);
  return layer;
}

test("the hydration recovery takes precedence over the empty state and isolates the viewer", () => {
  const view = render(
    createElement(CenterHarness, {
      failure: FAILURE,
      viewerState: EMPTY_VIEWER_STATE,
    }),
  );

  const alert = view.getByRole("alert", {
    name: "Failed to load PDF workspace",
  });
  const retry = view.getByRole("button", { name: "Retry" });
  const viewerLayer = requireInteractionLayer(view.container);
  const surface = alert.parentElement?.parentElement;
  assert.ok(surface);

  assert.equal(alert.querySelector("button"), null);
  assert.equal(document.activeElement, retry);
  assert.equal(view.queryByText("Open a paper to start reading"), null);
  assert.equal(viewerLayer.hasAttribute("inert"), true);
  assert.equal(viewerLayer.getAttribute("aria-hidden"), "true");
  assert.match(viewerLayer.className, /pointer-events-none/);
  assert.match(viewerLayer.className, /z-0/);
  assert.match(surface.className, /z-10/);
  for (const icon of surface.querySelectorAll("svg")) {
    assert.equal(icon.getAttribute("aria-hidden"), "true");
  }
});

test("the hydration recovery takes precedence over an open document and isolates the viewer", () => {
  const view = render(
    createElement(CenterHarness, {
      failure: FAILURE,
      viewerState: OPEN_VIEWER_STATE,
    }),
  );

  assert.ok(
    view.getByRole("alert", {
      name: "Failed to load PDF workspace",
    }),
  );
  assert.equal(
    requireInteractionLayer(view.container).hasAttribute("inert"),
    true,
  );
  assert.equal(view.queryByText("Open a paper to start reading"), null);
});

test("the empty state hides and isolates EmbedPDF when hydration has not failed", () => {
  const view = render(
    createElement(CenterHarness, {
      failure: null,
      viewerState: EMPTY_VIEWER_STATE,
    }),
  );
  const viewerLayer = requireInteractionLayer(view.container);
  const emptyStateHeading = view.getByRole("heading", {
    name: "Open a paper to start reading",
  });
  const emptyStateSurface = emptyStateHeading.parentElement?.parentElement;
  assert.ok(emptyStateSurface);

  assert.match(emptyStateSurface.className, /z-10/);
  assert.equal(view.queryByRole("alert"), null);
  assert.equal(viewerLayer.hasAttribute("inert"), true);
  assert.equal(viewerLayer.getAttribute("aria-hidden"), "true");
  assert.match(viewerLayer.className, /pointer-events-none/);
  assert.match(viewerLayer.className, /opacity-0/);
  assert.equal(view.queryByTestId("embedpdf-viewer-host"), null);
});

test("the empty-state drop target delegates validation to the upload action", () => {
  const delegatedFiles: File[] = [];
  const importLocalDocument: PdfViewerUploadContextValue["importLocalDocument"] =
    async (file) => {
      delegatedFiles.push(file);
    };
  const view = render(
    createElement(CenterHarness, {
      failure: null,
      importLocalDocument,
      viewerState: EMPTY_VIEWER_STATE,
    }),
  );
  const heading = view.getByRole("heading", {
    name: "Open a paper to start reading",
  });
  const dropTarget = heading.parentElement?.parentElement;
  assert.ok(dropTarget);
  const invalidFile = new File(["notes"], "Notes.txt", {
    type: "text/plain",
  });

  fireEvent.drop(dropTarget, { dataTransfer: { files: [invalidFile] } });

  assert.equal(delegatedFiles.length, 1);
  assert.equal(delegatedFiles[0], invalidFile);
});

test("an open document reveals and enables EmbedPDF", () => {
  const view = render(
    createElement(CenterHarness, {
      failure: null,
      viewerState: OPEN_VIEWER_STATE,
    }),
  );
  const viewerLayer = requireInteractionLayer(view.container);

  assert.equal(view.queryByText("Open a paper to start reading"), null);
  assert.equal(viewerLayer.hasAttribute("inert"), false);
  assert.equal(viewerLayer.hasAttribute("aria-hidden"), false);
  assert.doesNotMatch(viewerLayer.className, /pointer-events-none/);
  assert.doesNotMatch(viewerLayer.className, /opacity-0/);
  const viewerHost = view.getByTestId("embedpdf-viewer-host");
  const addToContextOverlay = view.getByTestId("add-to-context-overlay");
  assert.equal(viewerHost.parentElement, viewerLayer);
  assert.equal(addToContextOverlay.parentElement, viewerLayer);
});
