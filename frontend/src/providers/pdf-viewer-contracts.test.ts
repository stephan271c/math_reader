import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, memo } from "react";
import { render } from "@testing-library/react";

import { createViewerState } from "@/lib/pdf-viewer-state";
import {
  PdfViewerDocumentContext,
  type PdfViewerDocumentContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-document-context";
import {
  PdfViewerHighlightContext,
  usePdfViewerHighlights,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";

const stableHighlightActions = {
  clearDocumentHighlights: () => true,
  highlightBackendDocumentRegions: async () => true,
  reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
};

function documentContextValueFixture(
  stateVersion: number,
): PdfViewerDocumentContextValue {
  const viewerState =
    stateVersion === 0
      ? createViewerState()
      : {
          activeDocumentId: null,
          openDocumentIds: [`viewer-doc-${stateVersion}`],
          documents: {},
        };
  const currentPageByDocument: Record<string, number> =
    stateVersion === 0 ? {} : { "viewer-doc-1": stateVersion };

  return {
    activateDocument: () => {},
    closeDocument: async () => {},
    currentPageByDocument,
    getViewerSnapshot: () => ({
      viewerState,
      currentPageByDocument,
    }),
    isReady: stateVersion > 0,
    isDocumentOpen: () => false,
    openDocument: async () => {},
    openDocumentForHydration: async () => {},
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
    viewerState,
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
        value: documentContextValueFixture(stateVersion),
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
