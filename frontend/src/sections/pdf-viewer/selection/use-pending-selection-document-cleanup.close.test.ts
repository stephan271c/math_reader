import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { render, waitFor } from "@testing-library/react";

import { createPendingSelection } from "@/lib/chat/scope";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { PendingSelectionEntry } from "@/providers/selection";
import { pendingSelectionHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { usePendingSelectionDocumentCleanup } from "./use-pending-selection-document-cleanup";

function entry(
  id: string,
  viewerDocumentId: string,
  backendDocumentId: string,
): PendingSelectionEntry {
  const selection = createPendingSelection({
    identity: {
      backendDocumentId,
      type: "backend",
      viewerDocumentId,
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: id,
  });
  return {
    backendDocumentId,
    highlightOwner: pendingSelectionHighlightOwnerKey(id),
    highlightRegions: [{ page_index: 0, bbox_2d: [0, 0, 1, 1] }],
    id,
    rawSelection: selection,
    selection,
    status: "ready",
    viewerDocumentId,
  };
}

function state(openDocumentIds: string[]): ViewerState {
  return {
    activeDocumentId: openDocumentIds[0] ?? null,
    documents: Object.fromEntries(
      openDocumentIds.map((id) => [
        id,
        {
          backendDocumentId: id.replace("viewer", "backend"),
          error: null,
          id,
          source: "project" as const,
          status: "loaded" as const,
        },
      ]),
    ),
    openDocumentIds,
  };
}

test("closing A removes all A entries while preserving open B entries", async () => {
  const pendingSelections = [
    entry("a-1", "viewer-a", "backend-a"),
    entry("a-2", "viewer-a", "backend-a"),
    entry("b-1", "viewer-b", "backend-b"),
  ];
  const removed: PendingSelectionEntry[][] = [];

  function Harness({ viewerState }: { viewerState: ViewerState }) {
    usePendingSelectionDocumentCleanup({
      pendingSelections,
      removePendingEntries: (entries) => removed.push([...entries]),
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  const view = render(
    createElement(Harness, { viewerState: state(["viewer-a", "viewer-b"]) }),
  );
  assert.equal(removed.length, 0);
  view.rerender(createElement(Harness, { viewerState: state(["viewer-b"]) }));

  await waitFor(() => assert.equal(removed.length, 1));
  assert.deepEqual(
    removed[0]?.map(({ id }) => id),
    ["a-1", "a-2"],
  );
});

test("an entry remains while another open viewer maps to its backend document", async () => {
  const pendingSelections = [entry("a", "closed-viewer", "backend-a")];
  const removed: PendingSelectionEntry[][] = [];
  const viewerState: ViewerState = {
    activeDocumentId: "synced-preview",
    documents: {
      "synced-preview": {
        error: null,
        id: "synced-preview",
        source: "local-upload",
        status: "loaded",
      },
    },
    openDocumentIds: ["synced-preview"],
  };

  function Harness() {
    usePendingSelectionDocumentCleanup({
      pendingSelections,
      removePendingEntries: (entries) => removed.push([...entries]),
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({
          "synced-preview": "backend-a",
        }),
        getViewerState: () => viewerState,
      }),
      viewerState,
    });
    return null;
  }

  render(createElement(Harness));
  await Promise.resolve();
  assert.equal(removed.length, 0);
});
