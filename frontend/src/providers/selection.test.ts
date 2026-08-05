import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";

import { createPendingSelection } from "@/lib/chat/scope";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  MAX_PENDING_SELECTION_COUNT,
  MAX_PENDING_SELECTION_TEXT_CODE_POINTS,
  SelectionProvider,
  selectionTextCodePoints,
  useSelection,
  type PendingSelectionEntry,
} from "./selection";

type Controls = ReturnType<typeof useSelection>;

const region: DrawableHighlightRegion = {
  page_index: 0,
  bbox_2d: [0, 0, 10, 10],
};

function rawSelection(viewerDocumentId: string, text: string, pageIndex = 0) {
  return createPendingSelection({
    identity: { type: "viewer", viewerDocumentId },
    document_title: `${viewerDocumentId}.pdf`,
    pages: [
      {
        page_index: pageIndex,
        rects: [{ x0: 0, y0: 0, x1: 10, y1: 10 }],
      },
    ],
    text,
  });
}

function renderHarness(ids: string[] = []): () => Controls {
  let controls: Controls | undefined;
  let nextId = 0;

  function Probe() {
    controls = useSelection();
    return null;
  }

  render(
    createElement(
      SelectionProvider,
      {
        idFactory: () => ids[nextId++] ?? `entry-${nextId}`,
        scope: { apiUrl: "http://api.test", projectId: "project-1" },
      },
      createElement(Probe),
    ),
  );
  return () => {
    assert.ok(controls);
    return controls;
  };
}

test("provider reserves stable ordered entries and resolves them by ID", () => {
  const getControls = renderHarness(["a", "b"]);
  let firstId = "";
  let secondId = "";

  act(() => {
    const first = getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "first"),
    });
    const second = getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "second", 1),
    });
    assert.equal(first.ok, true);
    assert.equal(second.ok, true);
    if (first.ok) firstId = first.entry.id;
    if (second.ok) secondId = second.entry.id;
  });

  assert.deepEqual(
    getControls().pendingSelections.map(({ id, status }) => ({ id, status })),
    [
      { id: "a", status: "resolving" },
      { id: "b", status: "resolving" },
    ],
  );
  assert.notEqual(firstId, secondId);

  act(() => {
    const second = getControls().pendingSelections[1]!;
    assert.equal(
      getControls().resolvePendingSelection(secondId, {
        highlightRegions: [region],
        selection: { ...second.selection, text: "second resolved" },
      }),
      "resolved",
    );
    const first = getControls().pendingSelections[0]!;
    assert.equal(
      getControls().resolvePendingSelection(firstId, {
        highlightRegions: [region],
        selection: { ...first.selection, text: "first resolved" },
      }),
      "resolved",
    );
  });

  assert.deepEqual(
    getControls().pendingSelections.map(({ id, selection }) => ({
      id,
      text: selection.text,
    })),
    [
      { id: "a", text: "first resolved" },
      { id: "b", text: "second resolved" },
    ],
  );
});

test("provider removes only the captured IDs or matching document entries", () => {
  const getControls = renderHarness(["a1", "a2", "b1"]);

  act(() => {
    for (const [viewerDocumentId, backendDocumentId, text] of [
      ["viewer-a", "backend-a", "a one"],
      ["viewer-a", "backend-a", "a two"],
      ["viewer-b", "backend-b", "b one"],
    ] as const) {
      getControls().reservePendingSelection({
        backendDocumentId,
        highlightRegions: [region],
        rawSelection: rawSelection(viewerDocumentId, text),
      });
    }
  });

  let removed: PendingSelectionEntry[] = [];
  act(() => {
    removed = getControls().removeCapturedPendingSelections(["a2"]);
  });
  assert.deepEqual(
    removed.map(({ id }) => id),
    ["a2"],
  );
  assert.deepEqual(
    getControls().pendingSelections.map(({ id }) => id),
    ["a1", "b1"],
  );

  act(() =>
    getControls().removePendingSelectionsForDocument({
      backendDocumentId: "backend-a",
      viewerDocumentId: "unrelated-viewer-alias",
    }),
  );
  assert.deepEqual(
    getControls().pendingSelections.map(({ id }) => id),
    ["b1"],
  );
});

test("provider restores captured ready entries once without replacing newer selections", () => {
  const getControls = renderHarness(["captured-a", "captured-b", "newer"]);
  act(() => {
    for (const text of ["captured a", "captured b"] as const) {
      const admitted = getControls().reservePendingSelection({
        backendDocumentId: "backend-a",
        highlightRegions: [region],
        rawSelection: rawSelection("viewer-a", text),
      });
      assert.equal(admitted.ok, true);
      if (admitted.ok) {
        getControls().completePendingSelectionWithRawFallback(
          admitted.entry.id,
        );
      }
    }
  });
  const captured = [...getControls().pendingSelections];
  act(() => {
    getControls().removeCapturedPendingSelections(captured.map(({ id }) => id));
    getControls().reservePendingSelection({
      backendDocumentId: "backend-b",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-b", "newer"),
    });
  });

  let firstRestore = { omittedCount: -1, restoredCount: -1 };
  act(() => {
    firstRestore = getControls().restoreCapturedPendingSelections(captured);
  });
  assert.deepEqual(firstRestore, { omittedCount: 0, restoredCount: 2 });
  assert.deepEqual(
    getControls().pendingSelections.map(({ id }) => id),
    ["captured-a", "captured-b", "newer"],
  );

  assert.deepEqual(getControls().restoreCapturedPendingSelections(captured), {
    omittedCount: 0,
    restoredCount: 0,
  });
});

test("provider never reuses a removed ID and stale cleanup proves no ownership", () => {
  const getControls = renderHarness(["entry-a", "entry-a", "entry-b"]);
  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "first"),
    });
  });
  assert.equal(getControls().pendingSelections[0]?.id, "entry-a");

  let firstRemoval: PendingSelectionEntry[] = [];
  act(() => {
    firstRemoval = getControls().removeCapturedPendingSelections(["entry-a"]);
  });
  assert.deepEqual(
    firstRemoval.map(({ id }) => id),
    ["entry-a"],
  );

  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-b",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-b", "later"),
    });
  });
  assert.equal(getControls().pendingSelections[0]?.id, "entry-b");
  assert.deepEqual(
    getControls().removeCapturedPendingSelections(["entry-a"]),
    [],
  );
  assert.equal(getControls().pendingSelections[0]?.id, "entry-b");
});

test("provider applies count and per-selection Unicode code-point limits atomically", () => {
  const getControls = renderHarness();
  assert.equal(selectionTextCodePoints("a😀"), 2);

  act(() => {
    for (let index = 0; index < MAX_PENDING_SELECTION_COUNT; index += 1) {
      assert.equal(
        getControls().reservePendingSelection({
          backendDocumentId: "backend-a",
          highlightRegions: [region],
          rawSelection: rawSelection("viewer-a", "x"),
        }).ok,
        true,
      );
    }
  });
  const beforeRejectedCount = getControls().pendingSelections;
  assert.deepEqual(
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "overflow"),
    }),
    { ok: false, reason: "count-limit" },
  );
  assert.equal(getControls().pendingSelections, beforeRejectedCount);

  const textLimitHarness = renderHarness(["large", "second", "rejected"]);
  act(() => {
    assert.equal(
      textLimitHarness().reservePendingSelection({
        backendDocumentId: "backend-a",
        highlightRegions: [region],
        rawSelection: rawSelection(
          "viewer-a",
          `${"a".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS - 1)}😀`,
        ),
      }).ok,
      true,
    );
    assert.equal(
      textLimitHarness().reservePendingSelection({
        backendDocumentId: "backend-b",
        highlightRegions: [region],
        rawSelection: rawSelection(
          "viewer-b",
          "b".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS),
        ),
      }).ok,
      true,
    );
  });
  assert.equal(textLimitHarness().pendingSelections.length, 2);
  const beforeRejectedText = textLimitHarness().pendingSelections;
  assert.deepEqual(
    textLimitHarness().reservePendingSelection({
      backendDocumentId: "backend-b",
      highlightRegions: [region],
      rawSelection: rawSelection(
        "viewer-b",
        "z".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS + 1),
      ),
    }),
    { ok: false, reason: "raw-text-limit" },
  );
  assert.equal(textLimitHarness().pendingSelections, beforeRejectedText);
});

test("provider admits independently bounded selections above the former aggregate limit", () => {
  const getControls = renderHarness(["large", "next"]);

  act(() => {
    assert.equal(
      getControls().reservePendingSelection({
        backendDocumentId: "backend-a",
        highlightRegions: [region],
        rawSelection: rawSelection(
          "viewer-a",
          "a".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS - 1),
        ),
      }).ok,
      true,
    );
  });
  act(() => {
    assert.equal(
      getControls().reservePendingSelection({
        backendDocumentId: "backend-b",
        highlightRegions: [region],
        rawSelection: rawSelection(
          "viewer-b",
          "b".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS),
        ),
      }).ok,
      true,
    );
  });

  assert.deepEqual(
    getControls().pendingSelections.map(({ selection }) =>
      selectionTextCodePoints(selection.text),
    ),
    [
      MAX_PENDING_SELECTION_TEXT_CODE_POINTS - 1,
      MAX_PENDING_SELECTION_TEXT_CODE_POINTS,
    ],
  );
});

test("oversized resolved expansion settles as the ready raw fallback", () => {
  const getControls = renderHarness(["entry"]);
  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "raw fallback"),
    });
  });
  const entry = getControls().pendingSelections[0]!;

  act(() => {
    assert.equal(
      getControls().resolvePendingSelection(entry.id, {
        highlightRegions: [region],
        selection: {
          ...entry.selection,
          text: "x".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS + 1),
        },
      }),
      "limit-fallback",
    );
  });

  assert.equal(getControls().pendingSelections[0]?.status, "ready");
  assert.equal(
    getControls().pendingSelections[0]?.selection.text,
    "raw fallback",
  );
});
