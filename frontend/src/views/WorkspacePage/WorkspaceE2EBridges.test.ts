import "@/test/dom-test-setup";

import test, { beforeEach } from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import { act, render, waitFor } from "@testing-library/react";

import type { PendingSelection, PendingSelectionInput } from "@/lib/chat-scope";
import { SelectionProvider, useSelection } from "@/providers/selection";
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
    __mathReaderSetPendingSelection?: (
      selection: PendingSelectionInput | null,
    ) => void;
  };
  delete testWindow.__mathReaderSetPendingSelection;
});

test("workspace E2E bridges register pending selection window setter", async () => {
  const snapshots: Array<PendingSelection | null> = [];

  function Probe() {
    const { pendingSelection } = useSelection();

    useEffect(() => {
      snapshots.push(pendingSelection);
    }, [pendingSelection]);

    return null;
  }

  const { unmount } = render(
    createElement(
      SelectionProvider,
      null,
      createElement(WorkspaceE2EBridges),
      createElement(Probe),
    ),
  );
  const testWindow = window as typeof window & {
    __mathReaderSetPendingSelection?: (
      selection: PendingSelectionInput | null,
    ) => void;
  };

  await waitFor(() => {
    assert.equal(typeof testWindow.__mathReaderSetPendingSelection, "function");
  });

  act(() => {
    testWindow.__mathReaderSetPendingSelection?.(pendingSelectionInput());
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.identity.type, "backend");
  });

  act(() => {
    testWindow.__mathReaderSetPendingSelection?.(null);
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), null);
  });

  unmount();
  assert.equal(testWindow.__mathReaderSetPendingSelection, undefined);
});
