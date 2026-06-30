import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, createRef, memo } from "react";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { render } from "@testing-library/react";

import { createViewerState } from "@/lib/pdf-viewer-state";
import {
  PdfViewerActionsContext,
  PdfViewerStateContext,
  usePdfViewerActions,
} from "./PdfViewer";
import type { PdfViewerStateContextValue } from "./pdf-viewer/types";
import { createPdfViewerActionsTestValue } from "@/sections/pdf-viewer/test-utils";

const stablePdfActions = createPdfViewerActionsTestValue();

function stateValueFixture(stateVersion: number): PdfViewerStateContextValue {
  return {
    currentPageByDocument:
      stateVersion === 0 ? {} : { "viewer-doc-1": stateVersion },
    isReady: stateVersion > 0,
    localUploadListStateByTempId: {},
    viewerKey: "project-1",
    viewerRef: createRef<PDFViewerRef | null>(),
    viewerState:
      stateVersion === 0
        ? createViewerState()
        : {
            activeDocumentId: null,
            openDocumentIds: [`viewer-doc-${stateVersion}`],
            documents: {},
          },
  };
}

test("action-only PDF viewer consumers do not rerender on state context churn", () => {
  let renderCount = 0;
  const ActionOnlyConsumer = memo(function ActionOnlyConsumer() {
    usePdfViewerActions();
    renderCount += 1;
    return null;
  });

  function Harness({ stateVersion }: { stateVersion: number }) {
    return createElement(
      PdfViewerStateContext.Provider,
      { value: stateValueFixture(stateVersion) },
      createElement(
        PdfViewerActionsContext.Provider,
        { value: stablePdfActions },
        createElement(ActionOnlyConsumer),
      ),
    );
  }

  const view = render(createElement(Harness, { stateVersion: 0 }));

  assert.equal(renderCount, 1);

  view.rerender(createElement(Harness, { stateVersion: 1 }));

  assert.equal(renderCount, 1);
});
