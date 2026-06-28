import "@/test/dom-test-setup";

import test, { beforeEach } from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import { act, render, waitFor } from "@testing-library/react";

import {
  createPendingSelection,
  type PendingSelection,
  type PendingSelectionInput,
} from "@/lib/chat-scope";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { usePendingSelectionTestHelper, useSelection } from "./selection";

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
  useWorkspaceStateStore.setState({
    activeProjectId: null,
    localUploadsById: {},
    pendingSelection: null,
    projects: {},
    transientHighlightsByDocument: {},
  });
});

test("useSelection reads and writes pending selection without a provider", async () => {
  const selection = createPendingSelection(pendingSelectionInput());
  const snapshots: Array<PendingSelection | null> = [];
  let setSelection:
    | ReturnType<typeof useSelection>["setPendingSelection"]
    | null = null;

  function Probe() {
    const controls = useSelection();
    setSelection = controls.setPendingSelection;

    useEffect(() => {
      snapshots.push(controls.pendingSelection);
    }, [controls.pendingSelection]);

    return null;
  }

  render(createElement(Probe));

  await act(async () => {
    assert.ok(setSelection);
    setSelection(selection);
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), selection);
  });

  await act(async () => {
    assert.ok(setSelection);
    setSelection((current) => (current === selection ? null : current));
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), null);
  });
});

test("pending selection test helper registers window setter outside production", async () => {
  function Probe() {
    usePendingSelectionTestHelper();
    return null;
  }

  const { unmount } = render(createElement(Probe));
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

  assert.equal(
    useWorkspaceStateStore.getState().pendingSelection?.identity.type,
    "backend",
  );

  act(() => {
    testWindow.__mathReaderSetPendingSelection?.(null);
  });

  assert.equal(useWorkspaceStateStore.getState().pendingSelection, null);

  unmount();
  assert.equal(testWindow.__mathReaderSetPendingSelection, undefined);
});
