import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useEffect } from "react";
import { act, render, waitFor } from "@testing-library/react";

import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import { runViewerCloseCleanup } from "./pdf-viewer/viewer-close-cleanup";
import { SelectionProvider, useSelection } from "./selection";

test("viewer close cleanup clears pending selection through provider state", async () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc",
      viewerDocumentId: "viewer-doc",
    },
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
      },
    ],
    text: "Selected text",
  });
  const snapshots: Array<PendingSelection | null> = [];
  let clearPendingSelectionForDocument:
    | ReturnType<typeof useSelection>["clearPendingSelectionForDocument"]
    | null = null;

  function Probe() {
    const {
      clearPendingSelectionForDocument: clearForDocument,
      pendingSelection,
      setPendingSelection,
    } = useSelection();

    useEffect(() => {
      setPendingSelection(selection);
    }, [setPendingSelection]);

    useEffect(() => {
      clearPendingSelectionForDocument = clearForDocument;
    }, [clearForDocument]);

    useEffect(() => {
      snapshots.push(pendingSelection);
    }, [pendingSelection]);

    return null;
  }

  render(createElement(SelectionProvider, null, createElement(Probe)));

  await waitFor(() => {
    assert.equal(snapshots.at(-1), selection);
    assert.ok(clearPendingSelectionForDocument);
  });

  await act(async () => {
    assert.ok(clearPendingSelectionForDocument);
    runViewerCloseCleanup({
      cancelPendingSelectionRequestForDocument: () => {},
      clearAnnotationAutosaveState: () => {},
      clearDocumentHighlights: () => {},
      clearDocumentPageRestoreRuntime: () => {},
      clearLocalUploadForDocument: () => {},
      clearPendingSelectionForDocument,
      identity: {
        backendDocumentId: "backend-doc",
        viewerDocumentId: "viewer-doc",
      },
      removeClosedViewerDocument: () => {},
    });
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), null);
  });
});
