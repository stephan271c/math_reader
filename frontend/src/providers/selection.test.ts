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
import {
  PendingSelectionE2EBridge,
  SelectionProvider,
  useSelection,
} from "./selection";

type SelectionControls = ReturnType<typeof useSelection>;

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

async function renderSelectionHarness(
  initialSelection: PendingSelection,
): Promise<{
  controls: SelectionControls;
  snapshots: Array<PendingSelection | null>;
}> {
  const snapshots: Array<PendingSelection | null> = [];
  let controls: SelectionControls | null = null;

  function Probe() {
    const selectionControls = useSelection();
    controls = selectionControls;

    useEffect(() => {
      snapshots.push(selectionControls.pendingSelection);
    }, [selectionControls.pendingSelection]);

    return null;
  }

  render(createElement(SelectionProvider, null, createElement(Probe)));

  await act(async () => {
    assert.ok(controls);
    controls.setPendingSelection(initialSelection);
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), initialSelection);
  });

  assert.ok(controls);
  return { controls, snapshots };
}

beforeEach(() => {
  const testWindow = window as typeof window & {
    __mathReaderSetPendingSelection?: (
      selection: PendingSelectionInput | null,
    ) => void;
  };
  delete testWindow.__mathReaderSetPendingSelection;
});

test("useSelection reads and writes pending selection through the provider", async () => {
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

  render(createElement(SelectionProvider, null, createElement(Probe)));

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

test("pending selection E2E bridge registers window setter", async () => {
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
      createElement(PendingSelectionE2EBridge),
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

test("clearPendingSelectionForDocument clears backend identity matches", async () => {
  const selection = createPendingSelection(pendingSelectionInput());
  const { controls, snapshots } = await renderSelectionHarness(selection);

  act(() => {
    controls.clearPendingSelectionForDocument({
      backendDocumentId: "doc-1",
      viewerDocumentId: "other-viewer",
    });
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), null);
  });
});

test("clearPendingSelectionForDocument clears viewer identity matches", async () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer",
      viewerDocumentId: "viewer-local",
    },
    pages: pendingSelectionInput().pages,
    text: "Local selection",
  });
  const { controls, snapshots } = await renderSelectionHarness(selection);

  act(() => {
    controls.clearPendingSelectionForDocument({
      backendDocumentId: null,
      viewerDocumentId: "viewer-local",
    });
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), null);
  });
});

test("clearPendingSelectionForDocument preserves unrelated selections", async () => {
  const selection = createPendingSelection(pendingSelectionInput());
  const { controls, snapshots } = await renderSelectionHarness(selection);

  act(() => {
    controls.clearPendingSelectionForDocument({
      backendDocumentId: "other-doc",
      viewerDocumentId: "other-viewer",
    });
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1), selection);
  });
});
