import "@/test/dom-test-setup";

import test, { beforeEach } from "node:test";
import assert from "node:assert/strict";
import { createElement, useCallback, useEffect, useMemo } from "react";
import { act, render, waitFor } from "@testing-library/react";

import type { PendingSelectionInput } from "@/lib/chat/scope";
import {
  SelectionProvider,
  useSelection,
  type PendingSelectionEntry,
} from "@/providers/selection";
import {
  PdfViewerSelectionContext,
  type PdfViewerSelectionContextValue,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { WorkspaceE2EBridges } from "./WorkspaceE2EBridges";

function pendingSelectionInput(): PendingSelectionInput {
  return {
    identity: {
      type: "backend",
      backendDocumentId: "doc-1",
      viewerDocumentId: "viewer-1",
    },
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
      },
    ],
    text: "Selected text",
  };
}

beforeEach(() => {
  const testWindow = window as typeof window & {
    __mathReaderSetPendingSelections?: (
      selections: PendingSelectionInput[],
    ) => void;
  };
  delete testWindow.__mathReaderSetPendingSelections;
});

test("workspace E2E bridge replacement removes captured entries through the controller path", async () => {
  const snapshots: string[][] = [];
  const removedEntries: PendingSelectionEntry[][] = [];

  function ControllerPathHarness() {
    const { pendingSelections, removeCapturedPendingSelections } =
      useSelection();

    useEffect(() => {
      snapshots.push(pendingSelections.map((entry) => entry.selection.text));
    }, [pendingSelections]);

    const removePendingEntries = useCallback(
      (entries: readonly Pick<PendingSelectionEntry, "id">[]) => {
        removedEntries.push(
          removeCapturedPendingSelections(entries.map((entry) => entry.id)),
        );
      },
      [removeCapturedPendingSelections],
    );
    const selectionRuntimeValue = useMemo<PdfViewerSelectionContextValue>(
      () => ({
        addDraftToContext: () => null,
        removePendingEntries,
        viewerSelectionDraft: null,
      }),
      [removePendingEntries],
    );

    return createElement(
      PdfViewerSelectionContext.Provider,
      { value: selectionRuntimeValue },
      createElement(WorkspaceE2EBridges),
    );
  }

  const { unmount } = render(
    createElement(
      SelectionProvider,
      { scope: { apiUrl: "http://api.test", projectId: "project-1" } },
      createElement(ControllerPathHarness),
    ),
  );
  const testWindow = window as typeof window & {
    __mathReaderSetPendingSelections?: (
      selections: PendingSelectionInput[],
    ) => void;
  };

  await waitFor(() => {
    assert.equal(
      typeof testWindow.__mathReaderSetPendingSelections,
      "function",
    );
  });

  act(() => {
    testWindow.__mathReaderSetPendingSelections?.([
      pendingSelectionInput(),
      {
        ...pendingSelectionInput(),
        identity: {
          type: "backend",
          backendDocumentId: "doc-2",
          viewerDocumentId: "viewer-2",
        },
        text: "Second selection",
      },
    ]);
  });

  await waitFor(() => {
    assert.deepEqual(snapshots.at(-1), ["Selected text", "Second selection"]);
  });

  act(() => {
    testWindow.__mathReaderSetPendingSelections?.([]);
  });

  await waitFor(() => {
    assert.deepEqual(snapshots.at(-1), []);
  });
  assert.deepEqual(
    removedEntries.at(-1)?.map((entry) => entry.selection.text),
    ["Selected text", "Second selection"],
  );

  unmount();
  assert.equal(testWindow.__mathReaderSetPendingSelections, undefined);
});
