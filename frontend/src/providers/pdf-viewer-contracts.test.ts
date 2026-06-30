import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, memo } from "react";
import { render } from "@testing-library/react";

import { createViewerState } from "@/lib/pdf-viewer-state";
import { PdfViewerDocumentContext } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import {
  PdfViewerHighlightContext,
  usePdfViewerHighlights,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import type { PdfViewerStateContextValue } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

const stableHighlightActions = {
  clearDocumentHighlights: () => {},
  highlightBackendDocumentRegions: async () => {},
};

function stateValueFixture(stateVersion: number): PdfViewerStateContextValue {
  return {
    currentPageByDocument:
      stateVersion === 0 ? {} : { "viewer-doc-1": stateVersion },
    isReady: stateVersion > 0,
    localUploadListStateByTempId: {},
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

test("highlight-only PDF viewer consumers do not rerender on document context churn", () => {
  let renderCount = 0;
  const HighlightOnlyConsumer = memo(function HighlightOnlyConsumer() {
    usePdfViewerHighlights();
    renderCount += 1;
    return null;
  });

  function Harness({ stateVersion }: { stateVersion: number }) {
    return createElement(
      PdfViewerDocumentContext.Provider,
      {
        value: {
          ...stateValueFixture(stateVersion),
          activateDocument: () => {},
          closeDocument: async () => {},
          isDocumentOpen: () => false,
          openDocument: async () => {},
          setDocumentCurrentPage: () => {},
        },
      },
      createElement(
        PdfViewerHighlightContext.Provider,
        { value: stableHighlightActions },
        createElement(HighlightOnlyConsumer),
      ),
    );
  }

  const view = render(createElement(Harness, { stateVersion: 0 }));

  assert.equal(renderCount, 1);

  view.rerender(createElement(Harness, { stateVersion: 1 }));

  assert.equal(renderCount, 1);
});
