import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";

import { createPendingSelection } from "@/lib/chat/scope";
import { useSelection } from "@/providers/selection";
import { WorkspaceSelectionScope } from "@/views/WorkspacePage/workspace-selection-scope";

type Controls = ReturnType<typeof useSelection>;

function rawSelection(viewerDocumentId: string) {
  return createPendingSelection({
    identity: { type: "viewer", viewerDocumentId },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: "Selected text",
  });
}

test("pending collection survives thread/tab changes but resets with API/project scope", () => {
  let controls: Controls | undefined;
  function Probe() {
    controls = useSelection();
    return null;
  }
  function ScopedHarness({
    apiUrl,
    projectId,
    threadId: _threadId,
  }: {
    apiUrl: string;
    projectId: string;
    threadId: string;
  }) {
    return createElement(
      WorkspaceSelectionScope,
      { apiUrl, projectId },
      createElement(Probe),
    );
  }

  const view = render(
    createElement(ScopedHarness, {
      apiUrl: "http://api-a.test",
      projectId: "project-1",
      threadId: "thread-1",
    }),
  );
  assert.ok(controls);
  act(() => {
    controls!.reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [{ page_index: 0, bbox_2d: [0, 0, 1, 1] }],
      rawSelection: rawSelection("viewer-a"),
    });
  });
  assert.equal(controls.pendingSelections.length, 1);

  view.rerender(
    createElement(ScopedHarness, {
      apiUrl: "http://api-a.test",
      projectId: "project-1",
      threadId: "thread-2",
    }),
  );
  assert.equal(controls.pendingSelections.length, 1);

  view.rerender(
    createElement(ScopedHarness, {
      apiUrl: "http://api-a.test",
      projectId: "project-2",
      threadId: "thread-2",
    }),
  );
  assert.deepEqual(controls.pendingSelections, []);

  act(() => {
    controls!.reservePendingSelection({
      backendDocumentId: "backend-b",
      highlightRegions: [{ page_index: 0, bbox_2d: [0, 0, 1, 1] }],
      rawSelection: rawSelection("viewer-b"),
    });
  });
  assert.equal(controls.pendingSelections.length, 1);
  view.rerender(
    createElement(ScopedHarness, {
      apiUrl: "http://api-b.test",
      projectId: "project-2",
      threadId: "thread-2",
    }),
  );
  assert.deepEqual(controls.pendingSelections, []);
});
