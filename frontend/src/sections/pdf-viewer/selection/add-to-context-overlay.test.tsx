import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import { createPendingSelection } from "@/lib/chat/scope";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";
import { PdfViewerGeometryContext } from "@/sections/pdf-viewer/pdf-viewer-geometry-context";
import {
  PdfViewerSelectionContext,
  type PdfViewerSelectionContextValue,
} from "./pdf-viewer-selection-context";
import type { ViewerSelectionDraft } from "./selection-resolution-controller";
import { AddToContextOverlay } from "./add-to-context-overlay";

function rect(left: number, top: number, width: number, height: number) {
  return new DOMRect(left, top, width, height);
}

function draft(backendDocumentId: string | null): ViewerSelectionDraft {
  return {
    backendDocumentId,
    rawSelection: createPendingSelection({
      identity: { type: "viewer", viewerDocumentId: "viewer-a" },
      pages: [
        {
          page_index: 0,
          rects: [{ x0: 100, y0: 100, x1: 200, y1: 120 }],
        },
      ],
      text: "Selected text",
    }),
    revision: 7,
    viewerDocumentId: "viewer-a",
  };
}

async function flushAnimationFrame() {
  await new Promise<void>((resolve) => {
    window.requestAnimationFrame(() => resolve());
  });
}

test("overlay positions the accessible button, preserves selection on pointer-down, and reacts to viewport changes", async () => {
  const mutationParent = document.createElement("div");
  const mutationTarget = document.createElement("div");
  const viewportElement = document.createElement("div");
  const scrollerElement = document.createElement("div");
  mutationTarget.append(viewportElement);
  viewportElement.append(scrollerElement);
  mutationParent.append(mutationTarget);
  document.body.append(mutationParent);
  viewportElement.getBoundingClientRect = () => rect(0, 0, 500, 500);
  scrollerElement.getBoundingClientRect = () => rect(0, 0, 500, 1000);
  let layoutElements: PdfViewerLayoutElements = {
    scrollerElement,
    viewportElement,
  };
  let projectedTop = 100;
  let viewportListener: (() => void) | undefined;
  const addedRevisions: number[] = [];
  const selectionValue: PdfViewerSelectionContextValue = {
    acknowledgeActiveThreadSelectionHandoff: () => undefined,
    activeThreadSelectionHandoff: null,
    addDraftToContext: (revision) => {
      addedRevisions.push(revision);
      return null;
    },
    openPendingSelectionComment: async () => ({
      status: "unavailable" as const,
    }),
    deletePendingSelectionComment: () => undefined,
    getPendingSelectionSourceRects: () => [],
    handoffPendingEntries: () => undefined,
    removePendingEntries: () => undefined,
    viewerSelectionDraft: draft("backend-a"),
  };
  const geometryValue = {
    activeViewerDocumentId: "viewer-a",
    backendDocumentIdForViewerId: () => "backend-a",
    getPageContentBounds: () => null,
    getVisiblePageNumbers: () => [],
    getPageRectContentPosition: (
      _documentId: string,
      _pageIndex: number,
      selectionRect: {
        origin: { x: number; y: number };
        size: { width: number; height: number };
      },
    ) => ({
      origin: { x: selectionRect.origin.x, y: projectedTop },
      size: selectionRect.size,
    }),
    getViewerLayoutElements: (options?: PdfViewerLayoutElementOptions) =>
      !options?.forceRescan && options?.cachedElements
        ? options.cachedElements
        : layoutElements,
    getViewerLayoutMutationTarget: () => mutationParent.firstChild,
    subscribeToPdfViewportChanges: (
      _documentId: string,
      listener: () => void,
    ) => {
      viewportListener = listener;
      return () => {
        if (viewportListener === listener) viewportListener = undefined;
      };
    },
  };

  const view = render(
    createElement(
      PdfViewerGeometryContext.Provider,
      { value: geometryValue },
      createElement(
        PdfViewerSelectionContext.Provider,
        { value: selectionValue },
        createElement(AddToContextOverlay),
      ),
    ),
  );
  const overlay = view.getByTestId("add-to-context-overlay");
  overlay.getBoundingClientRect = () => rect(0, 0, 500, 500);
  await act(flushAnimationFrame);

  const button = await view.findByRole("button", { name: "Add to context" });
  assert.equal(button.style.top, "56px");
  assert.equal(button.style.left, "84px");
  assert.equal(overlay.classList.contains("pointer-events-none"), true);
  assert.equal(button.classList.contains("pointer-events-auto"), true);

  const pointerDown = new PointerEvent("pointerdown", {
    bubbles: true,
    cancelable: true,
  });
  button.dispatchEvent(pointerDown);
  assert.equal(pointerDown.defaultPrevented, true);
  button.click();
  assert.deepEqual(addedRevisions, [7]);

  const replacementTarget = document.createElement("div");
  const replacementViewport = document.createElement("div");
  const replacementScroller = document.createElement("div");
  replacementViewport.getBoundingClientRect = () => rect(0, 0, 500, 500);
  replacementScroller.getBoundingClientRect = () => rect(0, 40, 500, 1000);
  replacementTarget.append(replacementViewport);
  replacementViewport.append(replacementScroller);
  layoutElements = {
    scrollerElement: replacementScroller,
    viewportElement: replacementViewport,
  };
  act(() => {
    mutationParent.replaceChild(replacementTarget, mutationTarget);
  });
  await waitFor(() => assert.equal(button.style.top, "96px"));

  projectedTop = 180;
  await act(async () => {
    viewportListener?.();
    await flushAnimationFrame();
  });
  await waitFor(() => assert.equal(button.style.top, "176px"));
});

test("overlay explains unsynced drafts and hides stale active-document drafts", async () => {
  const viewportElement = document.createElement("div");
  const scrollerElement = document.createElement("div");
  viewportElement.getBoundingClientRect = () => rect(0, 0, 500, 500);
  scrollerElement.getBoundingClientRect = () => rect(0, 0, 500, 500);
  const geometryValue = {
    activeViewerDocumentId: "viewer-a" as string | null,
    backendDocumentIdForViewerId: () => null,
    getPageContentBounds: () => null,
    getVisiblePageNumbers: () => [],
    getPageRectContentPosition: () => ({
      origin: { x: 100, y: 100 },
      size: { width: 100, height: 20 },
    }),
    getViewerLayoutElements: () => ({ viewportElement, scrollerElement }),
    getViewerLayoutMutationTarget: () => null,
    subscribeToPdfViewportChanges: () => () => undefined,
  };
  const selectionValue = {
    acknowledgeActiveThreadSelectionHandoff: () => undefined,
    activeThreadSelectionHandoff: null,
    addDraftToContext: () => null,
    openPendingSelectionComment: async () => ({
      status: "unavailable" as const,
    }),
    deletePendingSelectionComment: () => undefined,
    getPendingSelectionSourceRects: () => [],
    handoffPendingEntries: () => undefined,
    removePendingEntries: () => undefined,
    viewerSelectionDraft: draft(null),
  } satisfies PdfViewerSelectionContextValue;
  const tree = (activeViewerDocumentId: string) =>
    createElement(
      PdfViewerGeometryContext.Provider,
      { value: { ...geometryValue, activeViewerDocumentId } },
      createElement(
        PdfViewerSelectionContext.Provider,
        { value: selectionValue },
        createElement(AddToContextOverlay),
      ),
    );
  const view = render(tree("viewer-a"));
  view.getByTestId("add-to-context-overlay").getBoundingClientRect = () =>
    rect(0, 0, 500, 500);
  await act(flushAnimationFrame);
  assert.match(
    (await view.findByRole("status")).textContent ?? "",
    /Sync this PDF/,
  );

  view.rerender(tree("viewer-b"));
  await waitFor(() => assert.equal(view.queryByRole("status"), null));
  assert.equal(view.queryByRole("button", { name: "Add to context" }), null);
});
