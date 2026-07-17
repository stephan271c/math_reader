import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, StrictMode } from "react";
import { act, render } from "@testing-library/react";

import { createLocalUploadViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import {
  usePdfAdapterEventBridgeRuntime,
  type PdfAdapterEventBridgeRuntime,
} from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import type { SelectionResolutionContext } from "./selection-resolution-controller";
import { PdfViewerSelectionControllerRuntime } from "./pdf-viewer-selection-runtime";
import { SELECTION_PREVIEW_HIGHLIGHT_OWNER } from "../highlights/transient-highlights";

const viewerState = {
  activeDocumentId: "viewer-doc",
  documents: {
    "viewer-doc": createLocalUploadViewerDocumentSnapshot({
      error: null,
      name: "viewer-doc.pdf",
      status: "loaded",
      viewerId: "viewer-doc",
    }),
  },
  openDocumentIds: ["viewer-doc"],
};

test("StrictMode replay registers a handler backed by a live selection controller", async () => {
  const clearedDocuments: string[] = [];
  const clearedPendingDocuments: string[] = [];
  const eventBridgeRuntimeRef: { current?: PdfAdapterEventBridgeRuntime } = {};
  const selectionContext = {
    apiUrl: "http://api.test",
    clearTransientHighlightOwner: (viewerDocumentId: string) => {
      clearedDocuments.push(viewerDocumentId);
      return true;
    },
    clearPendingSelectionForDocument: (identity) => {
      clearedPendingDocuments.push(identity.viewerDocumentId);
    },
    getViewerState: () => viewerState,
    replaceTransientHighlightOwner: () => ({ status: "applied" as const }),
    publishPendingSelection: () => undefined,
    selectionHighlightOwnerKey: SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    viewerIdentity: {
      backendDocumentIdForViewerId: () => "backend-doc",
      openViewerDocumentIdForBackendId: () => "viewer-doc",
    },
  } satisfies SelectionResolutionContext;

  function Harness() {
    const runtime = usePdfAdapterEventBridgeRuntime();
    eventBridgeRuntimeRef.current = runtime;
    return createElement(PdfViewerSelectionControllerRuntime, {
      registerSelectionHandler: runtime.registerSelectionHandler,
      selectionContext,
      viewerState,
    });
  }

  render(createElement(StrictMode, null, createElement(Harness)));
  const currentEventBridgeRuntime = eventBridgeRuntimeRef.current;
  assert.ok(currentEventBridgeRuntime);

  await act(async () => {
    await currentEventBridgeRuntime.syncPendingSelection({
      documentId: "viewer-doc",
      hasSelection: false,
      reader: null,
    });
  });

  assert.deepEqual(clearedDocuments, ["viewer-doc"]);
  assert.deepEqual(clearedPendingDocuments, ["viewer-doc"]);
});
