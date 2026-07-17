import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, createRef, StrictMode } from "react";
import { act, render } from "@testing-library/react";

import type { PdfSelectionEvent } from "@/sections/pdf-viewer/adapter/types";
import type {
  SelectionResolutionContext,
  SelectionResolutionController,
  ViewerSelectionDraft,
} from "./selection-resolution-controller";
import { PdfViewerSelectionControllerRuntime } from "./pdf-viewer-selection-runtime";

const viewerState = {
  activeDocumentId: "viewer-doc",
  documents: {
    "viewer-doc": {
      backendDocumentId: "backend-doc",
      error: null,
      id: "viewer-doc",
      name: "viewer-doc.pdf",
      source: "project" as const,
      status: "loaded" as const,
    },
  },
  openDocumentIds: ["viewer-doc"],
};

test("StrictMode replay leaves one live handler and selection end publishes only a draft", async () => {
  const handlers = new Set<(event: PdfSelectionEvent) => void>();
  const controllerRef = createRef<SelectionResolutionController | null>();
  const drafts: ViewerSelectionDraft[] = [];
  let reserveCount = 0;
  const selectionContext = {
    apiUrl: "http://api.test",
    projectId: "project-1",
    clearNativeSelection: () => true,
    clearTransientHighlightOwner: () => true,
    completePendingSelectionWithRawFallback: () => true,
    getViewerState: () => viewerState,
    publishViewerSelectionDraft: (value) => {
      if (value) drafts.push(value);
    },
    removeCapturedPendingSelections: () => undefined,
    replaceTransientHighlightOwner: () => ({ status: "applied" as const }),
    reservePendingSelection: () => {
      reserveCount += 1;
      return { ok: false as const, reason: "count-limit" as const };
    },
    resolvePendingSelection: () => "missing" as const,
    viewerIdentity: {
      backendDocumentIdForViewerId: () => "backend-doc",
      openViewerDocumentIdForBackendId: () => "viewer-doc",
    },
  } satisfies SelectionResolutionContext;

  const view = render(
    createElement(
      StrictMode,
      null,
      createElement(PdfViewerSelectionControllerRuntime, {
        controllerRef,
        registerSelectionEventHandler: (handler) => {
          handlers.add(handler);
          return () => handlers.delete(handler);
        },
        selectionContext,
        viewerState,
      }),
    ),
  );
  assert.equal(handlers.size, 1);

  await act(async () => {
    handlers
      .values()
      .next()
      .value?.({
        documentId: "viewer-doc",
        formattedSelection: [
          {
            pageIndex: 0,
            rect: { x: 1, y: 2, width: 10, height: 20 },
          },
        ],
        revision: 1,
        selectedText: Promise.resolve(["Selected text"]),
        type: "end",
      });
    await Promise.resolve();
  });

  assert.equal(drafts.at(-1)?.revision, 1);
  assert.equal(reserveCount, 0);
  view.unmount();
  assert.equal(handlers.size, 0);
});
