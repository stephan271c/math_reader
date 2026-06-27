import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, createRef, memo } from "react";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { render } from "@testing-library/react";

import type { ChatRunContext, CurrentPdfPageContext } from "@/lib/chat-scope";
import { createViewerState } from "@/lib/pdf-viewer-state";
import {
  PdfViewerActionsContext,
  PdfViewerStateContext,
} from "@/providers/PdfViewer";
import type {
  PdfViewerActionsContextValue,
  PdfViewerCurrentContextSnapshot,
  PdfViewerStateContextValue,
} from "@/providers/pdf-viewer/types";
import { useChatRunContext } from "./use-chat-run-context";

function stateValueFixture(stateVersion: number): PdfViewerStateContextValue {
  return {
    chatAnchorsByDocument:
      stateVersion === 0 ? {} : { "doc-1": [] },
    currentPageByDocument:
      stateVersion === 0 ? {} : { "viewer-doc-1": stateVersion },
    isReady: true,
    viewerKey: "project-1",
    viewerRef: createRef<PDFViewerRef | null>(),
    viewerState:
      stateVersion === 0
        ? createViewerState()
        : {
            activeDocumentId: "viewer-doc-1",
            openDocumentIds: ["viewer-doc-1"],
            documents: {},
          },
  };
}

test("chat run context reads current PDF snapshot only when callbacks run", () => {
  let snapshot: PdfViewerCurrentContextSnapshot = {
    currentPdfDocumentId: null,
    currentPdfName: null,
    currentPdfPage: null,
  };
  const actions = {
    activateDocument: () => {},
    backendDocumentIdForViewerId: () => null,
    clearDocumentHighlights: () => {},
    closeDocument: async () => {},
    getCurrentPdfContext: () => snapshot,
    getPageContentBounds: () => null,
    getPageRectContentPosition: () => null,
    highlightBackendDocumentRegions: async () => {},
    isDocumentOpen: () => false,
    onViewerReady: () => {},
    openDocument: async () => {},
    openLocalDocument: async () => {},
    refreshBackendDocumentChatAnchors: async () => {},
    removeChatAnchorsForThread: () => {},
    retryUpload: () => {},
    setDocumentCurrentPage: () => {},
    subscribeToPdfViewportChanges: () => () => {},
  } satisfies PdfViewerActionsContextValue;
  let renderCount = 0;
  let buildCurrentRunContext: (() => ChatRunContext) | undefined;

  const Consumer = memo(function Consumer() {
    renderCount += 1;
    buildCurrentRunContext = useChatRunContext({
      projectId: "project-1",
    }).buildCurrentRunContext;
    return null;
  });

  function Harness({ stateVersion }: { stateVersion: number }) {
    return createElement(
      PdfViewerStateContext.Provider,
      { value: stateValueFixture(stateVersion) },
      createElement(
        PdfViewerActionsContext.Provider,
        { value: actions },
        createElement(Consumer),
      ),
    );
  }

  const view = render(createElement(Harness, { stateVersion: 0 }));

  assert.equal(renderCount, 1);
  const initialBuildCurrentRunContext = buildCurrentRunContext;
  assert.ok(initialBuildCurrentRunContext);
  assert.equal(initialBuildCurrentRunContext().currentPdfDocumentId, null);

  const currentPdfPage: CurrentPdfPageContext = {
    document_id: "doc-1",
    page_index: 2,
    page_number: 3,
  };
  snapshot = {
    currentPdfDocumentId: "doc-1",
    currentPdfName: "Paper.pdf",
    currentPdfPage,
  };
  view.rerender(createElement(Harness, { stateVersion: 1 }));

  assert.equal(renderCount, 1);
  const latestBuildCurrentRunContext = buildCurrentRunContext;
  assert.ok(latestBuildCurrentRunContext);
  assert.deepEqual(latestBuildCurrentRunContext(), {
    agentApiKey: null,
    agentBaseUrl: null,
    agentModel: null,
    agentProvider: null,
    agentReasoningEffort: null,
    currentPdfDocumentId: "doc-1",
    currentPdfName: "Paper.pdf",
    currentPdfPage,
    project_id: "project-1",
    selection: null,
  });
});
